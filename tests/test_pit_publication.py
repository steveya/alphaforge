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
                status = kwargs["outcome"].status if composed else kwargs["status"]
                if status == "success" and failure == "success_metadata":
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
            published = _derived(reopened_reader)
            assert published == _derived(control) != baseline
            if composed:
                assert retry.effective_start_asof == expected.effective_start_asof
                history = getattr(pit, f"list_{kind}_runs")("publication").set_index("run_id")
                retry_run = history.loc[retry.run_id]
                assert retry_run["rows_written"] == retry.rows_written
                assert retry_run["max_output_asof"] == pd.Timestamp(
                    max(row[2] for row in published), tz="UTC"
                )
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


@pytest.mark.parametrize("workflow", ["pipeline", "expression_graph"], indirect=True)
def test_empty_run_preserves_window_and_resumes_from_existing_history(tmp_path, workflow):
    kind, spec, _ = workflow
    identity_col, count_col = (
        ("pipeline_id", "step_count") if kind == "pipeline" else ("graph_id", "node_count")
    )
    path = str(tmp_path / "history.duckdb")
    with duckdb.connect(path) as conn:
        PITAccessor(conn)
        conn.execute(
            f"""
            INSERT INTO pit_{kind}_runs (
                run_id, {identity_col}, incremental, max_output_asof,
                rows_written, {count_col}, status, started_utc, finished_utc
            ) VALUES (
                'existing', 'publication', false, TIMESTAMP '2024-02-10 03:00:00',
                4, 2, 'success', TIMESTAMP '2024-02-11', TIMESTAMP '2024-02-12'
            )
            """
        )

    with duckdb.connect(path) as conn:
        pit = PITAccessor(conn)
        apply = getattr(pit, f"apply_{kind}")
        list_runs = getattr(pit, f"list_{kind}_runs")
        existing = list_runs("publication").iloc[0]
        assert existing["run_id"] == "existing"
        assert existing["rows_written"] == 4
        assert existing[count_col] == 2
        assert existing["max_output_asof"] == pd.Timestamp("2024-02-10 03:00Z")

        result = apply(
            spec,
            start_obs=pd.Timestamp("2024-01-01"),
            end_obs=pd.Timestamp("2024-01-31"),
            start_asof=pd.Timestamp("2024-02-01 01:00+02:00"),
            end_asof=pd.Timestamp("2024-02-17 09:00-05:00"),
            incremental=True,
            since_asof=pd.Timestamp("2024-02-09 07:00+03:00"),
            since_run_id="existing",
        )
        assert result.status == "success"
        assert result.rows_written == 0
        history = list_runs("publication").set_index("run_id", drop=False)
        retained = history.loc["existing"]
        pd.testing.assert_series_equal(retained.isna(), existing.isna(), check_names=False)
        pd.testing.assert_series_equal(retained.dropna(), existing.dropna(), check_names=False)
        resumed = history.loc[result.run_id]
        assert resumed[identity_col] == "publication"
        assert resumed["status"] == "success"
        assert resumed["incremental"]
        assert resumed[count_col] == 2
        assert resumed["rows_written"] == 0
        assert pd.isna(resumed["max_output_asof"])
        assert resumed["start_obs"] == pd.Timestamp("2024-01-01", tz="UTC")
        assert resumed["end_obs"] == pd.Timestamp("2024-01-31", tz="UTC")
        assert resumed["start_asof"] == pd.Timestamp("2024-01-31 23:00Z")
        assert resumed["end_asof"] == pd.Timestamp("2024-02-17 14:00Z")
        assert resumed["requested_since_asof"] == pd.Timestamp("2024-02-09 04:00Z")
        assert resumed["requested_since_run_id"] == "existing"
        assert resumed["effective_start_asof"] == existing["max_output_asof"]
        assert resumed["started_utc"] == result.run_started_utc.floor("us")
        assert resumed["finished_utc"] == result.run_finished_utc.floor("us")


def test_publication_records_rejected_commit_after_automatic_rollback(tmp_path):
    path = str(tmp_path / "writer.duckdb")
    with duckdb.connect(path) as writer, duckdb.connect(path) as reader:
        pit = PITAccessor(writer)
        pit.upsert_pit_observations(_observations())
        spec = PITTransformSpec("raw", "first", op="diff", params={"periods": 1})

        class RejectCommit:
            def execute(self, statement, *args, **kwargs):
                if statement == "COMMIT":
                    assert _derived(writer)
                    assert _derived(reader) == []
                    # A rejected DuckDB commit can have already rolled back.
                    writer.execute("ROLLBACK")
                    raise duckdb.TransactionException("injected commit rejection")
                return writer.execute(statement, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(writer, name)

        pit.conn = RejectCommit()
        with pytest.raises(duckdb.TransactionException, match="injected commit rejection"):
            pit.apply_transform(spec)
        assert _derived(reader) == []
        assert pit.list_transforms().empty
        assert reader.execute(
            "SELECT status, rows_written FROM pit_transform_runs"
        ).fetchall() == [("failed", 0)]


def test_publication_preserves_native_insert_error(tmp_path):
    with duckdb.connect(str(tmp_path / "writer.duckdb")) as writer:
        writer.execute(
            """
            CREATE TABLE pit_observations (
                series_key TEXT NOT NULL CHECK (series_key <> 'first'),
                obs_date TIMESTAMP NOT NULL,
                asof_utc TIMESTAMP NOT NULL,
                value DOUBLE,
                release_time_utc TIMESTAMP,
                revision_id TEXT,
                source TEXT,
                meta_json TEXT,
                ingested_utc TIMESTAMP NOT NULL DEFAULT now(),
                UNIQUE(series_key, obs_date, asof_utc)
            )
            """
        )
        pit = PITAccessor(writer)
        pit.upsert_pit_observations(_observations())
        spec = PITTransformSpec("raw", "first", op="diff", params={"periods": 1})

        with pytest.raises(duckdb.ConstraintException, match="CHECK constraint failed"):
            pit.apply_transform(spec)
        assert _derived(writer) == []
        assert writer.execute(
            "SELECT status, rows_written FROM pit_transform_runs"
        ).fetchall() == [("failed", 0)]
        with pytest.raises(duckdb.CatalogException, match="pit_incoming"):
            writer.execute("SELECT * FROM pit_incoming").fetchall()
