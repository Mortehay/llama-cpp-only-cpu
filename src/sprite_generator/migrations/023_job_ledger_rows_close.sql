-- --------------------------------------------------------------------------
-- A ledger row that points at a job is CLOSED when the job ends.
-- --------------------------------------------------------------------------
--
-- `POST /api/jobs` (and every other 202 route that owns a `jobs` row) writes a
-- `generations` row with status `running` and `job_id` set - and nothing ever
-- closed it. activity_v hid that for STATUS, which it reads from the job while
-- the ledger says running, but took finished_at and duration_ms from the
-- ledger row, so every finished something2 sheet showed both as null. Measured
-- 2026-11-09: 117 of 117 job-linked ledger rows still `running`, all 117 jobs
-- terminal.
--
-- Two fixes, both here so the history is repaired as well as the future:
--
-- 1. A trigger on `jobs` closes the ledger row the moment the job reaches a
--    terminal status. A trigger rather than code in each task: sheets,
--    redraws, tiles, maps and props all end in different functions, and the
--    one place every one of them goes through is this UPDATE.
--    `cancelling` is NOT terminal (jobs.TERMINAL) - the card is still busy.
--
-- 2. activity_v's ledger arm falls back to the job's own finished_at and
--    started_at -> finished_at duration, so a row is right even if a ledger
--    row was ever left open again.
--
-- The backfill closes the 117 existing rows from their jobs' own timestamps.

CREATE OR REPLACE FUNCTION close_job_ledger_rows() RETURNS trigger AS $$
BEGIN
    IF NEW.status IN ('done', 'failed', 'cancelled')
       AND NEW.status IS DISTINCT FROM OLD.status THEN
        UPDATE generations
           SET status      = NEW.status,
               finished_at = COALESCE(NEW.finished_at, now()),
               duration_ms = CASE WHEN NEW.started_at IS NOT NULL
                                  THEN (EXTRACT(EPOCH FROM
                                        COALESCE(NEW.finished_at, now())
                                        - NEW.started_at) * 1000)::integer
                             END,
               error       = COALESCE(generations.error, NEW.error)
         WHERE job_id = NEW.id
           AND status = 'running';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS jobs_close_ledger ON jobs;
CREATE TRIGGER jobs_close_ledger
    AFTER UPDATE OF status ON jobs
    FOR EACH ROW EXECUTE FUNCTION close_job_ledger_rows();

-- Backfill: every open ledger row whose job has already ended.
UPDATE generations g
   SET status      = j.status,
       finished_at = COALESCE(j.finished_at, j.updated_at),
       duration_ms = CASE WHEN j.started_at IS NOT NULL
                               AND COALESCE(j.finished_at, j.updated_at) IS NOT NULL
                          THEN (EXTRACT(EPOCH FROM
                                COALESCE(j.finished_at, j.updated_at)
                                - j.started_at) * 1000)::integer
                     END,
       error       = COALESCE(g.error, j.error)
  FROM jobs j
 WHERE j.id = g.job_id
   AND g.status = 'running'
   AND j.status IN ('done', 'failed', 'cancelled');

-- The view, as in 022, with the ledger arm's finished_at and duration_ms
-- falling back to the job. DROP + CREATE for the reason 022 records
-- (CREATE OR REPLACE matches columns by position).
DROP VIEW IF EXISTS activity_v;
CREATE VIEW activity_v AS
    SELECT
        CASE
            WHEN g.route LIKE 'internal:%' OR g.route LIKE 'bench%' THEN 'internal'
            WHEN g.principal_id IS NOT NULL THEN 'api'
            WHEN g.principal_name = 'legacy SPRITE_API_TOKEN' THEN 'api'
            ELSE 'unknown'
        END                    AS source,
        CASE WHEN g.job_id IS NOT NULL THEN 'job' ELSE 'sync' END AS lane,
        g.id::text             AS id,
        g.kind                 AS kind,
        g.name                 AS name,
        CASE
            WHEN g.status <> 'running' THEN g.status
            WHEN si.id IS NOT NULL THEN
                CASE
                    WHEN COALESCE(si.error, '') <> '' THEN 'failed'
                    WHEN si.file_path IS NOT NULL     THEN 'done'
                    ELSE 'running'
                END
            WHEN j.id IS NOT NULL THEN j.status
            ELSE g.status
        END                    AS status,
        g.served_from          AS served_from,
        COALESCE(NULLIF(g.prompt, ''), '(no prompt)') AS title,
        COALESCE(g.model, si.llm_name) AS model,
        COALESCE(g.file_path, si.file_path, j.sheet_path) AS file_path,
        g.job_id               AS job_id,
        COALESCE(g.error, NULLIF(si.error, ''), j.error) AS error,
        COALESCE(g.duration_ms, si.duration_ms::integer,
                 CASE WHEN j.started_at IS NOT NULL AND j.finished_at IS NOT NULL
                      THEN (EXTRACT(EPOCH FROM j.finished_at - j.started_at)
                            * 1000)::integer
                 END)          AS duration_ms,
        g.principal_name       AS requested_by,
        g.client_addr          AS client_addr,
        g.forwarded_for        AS forwarded_for,
        g.created_at           AS created_at,
        COALESCE(g.finished_at, j.finished_at) AS finished_at
    FROM generations g
    LEFT JOIN sprite_images si ON si.id = g.image_id
    LEFT JOIN jobs j           ON j.id = g.job_id
    WHERE g.deleted = false
UNION ALL
    SELECT
        'unknown'::text,
        'job'::text,
        j.id::text,
        COALESCE(j.kind, NULLIF(j.spec ->> 'kind', ''), 'sheet'),
        NULLIF(j.spec ->> 'name', ''),
        j.status,
        'generated'::text,
        COALESCE(NULLIF(j.spec ->> 'prompt', ''), 'job ' || left(j.id::text, 8)),
        NULL::text,
        j.sheet_path,
        j.id,
        j.error,
        -- The job arm had no duration at all; it has the same two timestamps.
        CASE WHEN j.started_at IS NOT NULL AND j.finished_at IS NOT NULL
             THEN (EXTRACT(EPOCH FROM j.finished_at - j.started_at)
                   * 1000)::integer
        END,
        'unattributed (queued before the ledger covered this route)'::text,
        NULL::text,
        NULL::text,
        j.created_at,
        j.finished_at
    FROM jobs j
    WHERE j.deleted = false
      AND NOT EXISTS (SELECT 1 FROM generations g2
                      WHERE g2.job_id = j.id AND g2.deleted = false)
UNION ALL
    SELECT
        'unknown'::text,
        'sync'::text,
        si.id::text,
        COALESCE(si.image_type, 'core'),
        NULL::text,
        CASE
            WHEN COALESCE(si.error, '') <> '' THEN 'failed'
            WHEN si.file_path IS NOT NULL     THEN 'done'
            ELSE 'running'
        END,
        'generated'::text,
        COALESCE(NULLIF(si.prompt, ''), 'task ' || si.id::text),
        si.llm_name,
        si.file_path,
        NULL::uuid,
        NULLIF(si.error, ''),
        si.duration_ms::integer,
        'unattributed (generated before the ledger existed)'::text,
        NULL::text,
        NULL::text,
        si.timestamp,
        NULL::timestamptz
    FROM sprite_images si
    WHERE si.deleted = false
      AND NOT EXISTS (SELECT 1 FROM generations g3
                      WHERE g3.image_id = si.id AND g3.deleted = false);
