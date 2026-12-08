import duckdb
import pandas as pd
import pytest

from alphaforge.pit.accessor import PITAccessor
from alphaforge.pit.exceptions import PITContractError
from alphaforge.pit.models import PITExpressionGraphSpec, PITExpressionNode
from alphaforge.pit.pipelines import PITPipelineSpec, PITPipelineStep
from alphaforge.pit.transforms import PITTransformSpec


def _observations():
    return pd.DataFrame(
        {
            "series_key": ["raw"] * 4,
            "obs_date": pd.date_range("2024-01-01", periods=4),
            "asof_utc": pd.Timestamp("2024-02-01", tz="UTC"),
            "value": [1.0, 3.0, 6.0, 10.0],
        }
    )


def _corrections():
    rows = _observations().iloc[[-1]].copy()
    corrected = rows.assign(value=18.0)
    new_vintage = rows.assign(asof_utc=pd.Timestamp("2024-03-01", tz="UTC"), value=25.0)
    return pd.concat([corrected, new_vintage], ignore_index=True)


def _derived(conn):
    return conn.execute(
        """
        SELECT series_key, obs_date, asof_utc, value, source, meta_json
        FROM pit_observations
        WHERE series_key <> 'raw'
        ORDER BY series_key, obs_date, asof_utc
        """
    ).fetchall()


@pytest.fixture(params=["transform", "pipeline", "expression_graph"])
def workflow(request):
    kind = request.param
    first = PITTransformSpec("raw", "first", op="diff", params={"periods": 1})
    if kind == "transform":
        return kind, first, "pit_transforms"
    if kind == "pipeline":
        spec = PITPipelineSpec(
            pipeline_id="publication",
            steps=(
                PITPipelineStep("first", first),
                PITPipelineStep(
                    "second",
                    PITTransformSpec("first", "second", op="diff", params={"periods": 1}),
                    depends_on=("first",),
                ),
            ),
        )
        return kind, spec, "pit_pipelines"
    spec = PITExpressionGraphSpec(
        graph_id="publication",
        nodes=(
            PITExpressionNode("first", "first", "x * 2", {"x": "raw"}),
            PITExpressionNode("second", "second", "x + 1", {"x": "first"}),
        ),
    )
    return kind, spec, "pit_expression_graphs"


@pytest.mark.parametrize("failure", ["nested_write", "success_metadata", "interrupted"])
def test_publication_rolls_back_and_retry_matches_uninterrupted(
    tmp_path, workflow, failure, monkeypatch
):
    kind, spec, catalog = workflow
    composed = kind != "transform"
    writer_path = str(tmp_path / "writer.duckdb")
    control_path = str(tmp_path / "control.duckdb")
    with duckdb.connect(writer_path) as writer, duckdb.connect(control_path) as control:
        pit = PITAccessor(writer)
        uninterrupted = PITAccessor(control)
        for accessor in (pit, uninterrupted):
            accessor.upsert_pit_observations(_observations())
            getattr(accessor, f"apply_{kind}")(spec, overwrite=True)
            accessor.upsert_pit_observations(_corrections())

        runs_table = f"pit_{kind}_runs"
        read_successes = f"SELECT * FROM {runs_table} WHERE status = 'success' ORDER BY run_id"
        read_catalog = f"SELECT * FROM {catalog} ORDER BY 1"
        read_step_runs = "SELECT * FROM pit_transform_runs ORDER BY run_id"
        with duckdb.connect(writer_path) as reader:
            baseline = _derived(reader)
            baseline_runs = reader.execute(read_successes).fetchall()
            baseline_catalog = reader.execute(read_catalog).fetchall()
            baseline_steps = reader.execute(read_step_runs).fetchall()
            assert baseline and len(baseline_runs) == 1
            options = {"overwrite": True}
            if composed:
                options["incremental"] = True

            def assert_previous_publication(conn):
                assert _derived(conn) == baseline
                assert conn.execute(read_successes).fetchall() == baseline_runs
                assert conn.execute(read_catalog).fetchall() == baseline_catalog
                if composed:
                    assert conn.execute(read_step_runs).fetchall() == baseline_steps

            def fail_after_write():
                assert _derived(writer) != baseline
                assert_previous_publication(reader)
                if failure == "interrupted":
                    raise KeyboardInterrupt
                # A real DuckDB error marks the writer transaction as aborted.
                writer.execute("SELECT CAST('injected failure' AS INTEGER)").fetchall()

            insert = getattr(pit, f"_insert_{kind}_run")

            def insert_run(**kwargs):
                insert(**kwargs)
                if kwargs["status"] == "success" and failure == "success_metadata":
                    fail_after_write()

            upsert = pit.upsert_pit_observations

            def upsert_rows(frame, **kwargs):
                upsert(frame, **kwargs)
                last_output = "second" if composed else "first"
                if failure != "success_metadata" and set(frame["series_key"]) == {last_output}:
                    fail_after_write()

            with monkeypatch.context() as patch:
                patch.setattr(pit, f"_insert_{kind}_run", insert_run)
                patch.setattr(pit, "upsert_pit_observations", upsert_rows)
                expected_exception = (
                    KeyboardInterrupt if failure == "interrupted" else duckdb.ConversionException
                )
                with pytest.raises(expected_exception):
                    getattr(pit, f"apply_{kind}")(spec, **options)
            assert_previous_publication(reader)
            failed_runs = reader.execute(
                f"SELECT run_id, rows_written FROM {runs_table} WHERE status = 'failed'"
            ).fetchall()
            assert len(failed_runs) == 1
            failed_run_id, rows_written = failed_runs[0]
            assert rows_written == 0
            if composed:
                assert reader.execute(
                    f"SELECT max_output_asof FROM {runs_table} WHERE run_id = ?",
                    [failed_run_id],
                ).fetchone() == (None,)
                with pytest.raises(PITContractError, match="successful"):
                    getattr(pit, f"apply_{kind}")(
                        spec, incremental=True, since_run_id=failed_run_id
                    )

        with duckdb.connect(writer_path) as reopened_reader:
            assert_previous_publication(reopened_reader)
            with monkeypatch.context() as patch:
                def observe_commit(**kwargs):
                    insert(**kwargs)
                    assert_previous_publication(reopened_reader)

                patch.setattr(pit, f"_insert_{kind}_run", observe_commit)
                retry = getattr(pit, f"apply_{kind}")(spec, **options)
            expected = getattr(uninterrupted, f"apply_{kind}")(spec, **options)
            assert retry.rows_written == expected.rows_written > 0
            if composed:
                assert retry.effective_start_asof == expected.effective_start_asof
            assert _derived(reopened_reader) == _derived(control) != baseline
            assert len(reopened_reader.execute(read_successes).fetchall()) == 2


def test_publication_rejects_caller_transaction_without_aborting_it(tmp_path, workflow):
    kind, spec, _ = workflow
    with duckdb.connect(str(tmp_path / "writer.duckdb")) as conn:
        pit = PITAccessor(conn)
        conn.begin()
        pit.upsert_pit_observations(_observations())

        with pytest.raises(PITContractError, match="open DuckDB transaction"):
            getattr(pit, f"apply_{kind}")(spec)
        if kind == "transform":
            assert pit.apply_transform(spec, persist=False).rows_written > 0
        else:
            with pytest.raises(PITContractError, match="open DuckDB transaction"):
                getattr(pit, f"preview_{kind}")(spec)
        assert _derived(conn) == []
        conn.commit()
        assert getattr(pit, f"apply_{kind}")(spec).rows_written > 0
