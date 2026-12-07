-- "Check first" items: versions and the settings this benchmark depends on.
SELECT now() AS checked_at;
SELECT version();
SELECT extversion AS pgvector_installed FROM pg_extension WHERE extname = 'vector';
SELECT string_agg(version, ', ' ORDER BY version) AS pgvector_available FROM pg_available_extension_versions WHERE name = 'vector';
SELECT name, setting, unit, source, context
FROM pg_settings
WHERE name IN ('work_mem', 'maintenance_work_mem', 'max_parallel_maintenance_workers', 'max_parallel_workers',
               'max_parallel_workers_per_gather', 'max_worker_processes', 'shared_buffers', 'effective_cache_size',
               'random_page_cost', 'jit', 'max_connections')
ORDER BY name;
SELECT rolname, rolsuper, rolcreatedb, rolcreaterole FROM pg_roles WHERE rolname = current_user;
SHOW ssl;
-- Can a customer change the build settings in a session?
SET maintenance_work_mem = '2GB';
SET max_parallel_maintenance_workers = 3;
SHOW maintenance_work_mem;
SHOW max_parallel_maintenance_workers;
