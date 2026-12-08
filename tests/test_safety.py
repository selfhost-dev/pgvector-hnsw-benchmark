import pytest

from safety import destructive_allowed, memory_value, safe_label, set_statement


def render(stmt):
    """Render a psycopg.sql statement without a connection, for checking its text."""
    return stmt.as_string(None)


def test_set_statement_quotes_the_value_as_a_literal():
    assert render(set_statement("hnsw.ef_search", "40")) == "SET hnsw.ef_search = '40'"


def test_set_statement_keeps_an_injected_value_inside_the_literal():
    text = render(set_statement("hnsw.ef_search", "40'; DROP TABLE items; --"))
    assert text == "SET hnsw.ef_search = '40''; DROP TABLE items; --'"


@pytest.mark.parametrize("name", ["hnsw.ef_search; DROP TABLE items", "x = 1", "", "a.b.c", "Hnsw.Ef"])
def test_set_statement_refuses_a_setting_name_that_is_not_a_plain_name(name):
    with pytest.raises(ValueError):
        set_statement(name, "1")


@pytest.mark.parametrize("value", ["7500MB", "8GB", "524288kB", "512", "1TB"])
def test_memory_value_accepts_postgres_memory_sizes(value):
    assert memory_value(value) == value


@pytest.mark.parametrize("value", ["7500MB'; DROP INDEX items_ann; --", "8 GB", "-1MB", "lots"])
def test_memory_value_refuses_anything_else(value):
    with pytest.raises(ValueError):
        memory_value(value)


def test_safe_label_cannot_leave_the_results_folder():
    assert safe_label("../../scripts/common") == ".._.._scripts_common"
    assert "/" not in safe_label("a/b")


def test_safe_label_keeps_ordinary_labels():
    assert safe_label("grid_m16_efc64") == "grid_m16_efc64"


@pytest.mark.parametrize("env,allowed", [({}, False), ({"BENCH_ALLOW_DESTRUCTIVE": "0"}, False),
                                         ({"BENCH_ALLOW_DESTRUCTIVE": "1"}, True)])
def test_destructive_steps_need_an_explicit_opt_in(env, allowed):
    assert destructive_allowed(env) is allowed
