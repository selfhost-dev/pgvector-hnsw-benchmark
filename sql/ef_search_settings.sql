-- Where hnsw.ef_search can and cannot be set. Run with: psql -X -e -f sql/ef_search_settings.sql
-- Needs the items_ann HNSW index. Each statement's output is the evidence.
-- Errors are part of the evidence, so psql keeps going after them. ON_ERROR_ROLLBACK lets the
-- transaction in step 4 continue after a failed statement.
\set ON_ERROR_STOP off
\set ON_ERROR_ROLLBACK on

-- 1. It is not an index option: this fails.
ALTER INDEX items_ann SET (ef_search = 100);

-- 2. Session level.
SET hnsw.ef_search = 100;
SHOW hnsw.ef_search;
RESET hnsw.ef_search;

-- 3. Transaction level: SET LOCAL lasts until COMMIT, which is what a transaction-mode pooler needs.
BEGIN;
SET LOCAL hnsw.ef_search = 100;
SHOW hnsw.ef_search;
COMMIT;
SHOW hnsw.ef_search;

-- 4. Per database and per role: the default for every new session. Run inside a transaction that
-- is rolled back, so nothing stays behind if the script stops half way.
BEGIN;
ALTER DATABASE :"DBNAME" SET hnsw.ef_search = 100;
ALTER ROLE CURRENT_USER SET hnsw.ef_search = 100;
SELECT coalesce(d.datname, '(all)') AS database, coalesce(r.rolname, '(all)') AS role, s.setconfig
FROM pg_db_role_setting s
LEFT JOIN pg_database d ON d.oid = s.setdatabase
LEFT JOIN pg_roles r ON r.oid = s.setrole
WHERE array_to_string(s.setconfig, ',') LIKE '%hnsw%';
ROLLBACK;

-- 5. Out of range values.
SET hnsw.ef_search = 0;
SET hnsw.ef_search = 1001;
