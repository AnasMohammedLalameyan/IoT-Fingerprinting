-- profiling_schemas.sql
-- SQLite schema for the IoT Fingerprinting persistent device registry.
-- Addresses Research Gap G5: persistent device profiling.
--
-- Tables:
--   devices            — one row per confirmed device (keyed by MAC address)
--   behavioral_stats   — per-inference feature snapshot for longitudinal tracking
--   alerts             — anomaly event log
--
-- Usage:
--   sqlite3 fingerprints.db < profiling_schemas.sql
-- Or created programmatically by FingerprintRegistry.__init__().

PRAGMA journal_mode = WAL;   -- Enable WAL mode for better concurrent read/write
PRAGMA foreign_keys = ON;

-- ─────────────────────────────────────────────────────────────────────────────
-- devices: One row per unique network device
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS devices (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    mac_address         TEXT    NOT NULL UNIQUE,   -- Primary device key
    ip_address          TEXT    DEFAULT '',        -- Most recently observed IP
    device_type         TEXT    NOT NULL,          -- Assigned device class label
    confidence          REAL    NOT NULL,          -- Latest Stage 2 confidence [0,1]
    first_seen          TEXT    NOT NULL,          -- ISO-8601 timestamp
    last_seen           TEXT    NOT NULL,          -- ISO-8601 timestamp (updated each inference)
    observation_count   INTEGER NOT NULL DEFAULT 1,
    is_iot              INTEGER NOT NULL DEFAULT 1, -- 1=IoT, 0=non-IoT
    notes               TEXT    DEFAULT ''         -- Free-text annotation field
);

-- ─────────────────────────────────────────────────────────────────────────────
-- behavioral_stats: Per-inference feature snapshot for drift detection
-- Stores a JSON-encoded feature vector alongside the inference timestamp.
-- Kept lightweight: only the selected top-N features are stored.
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS behavioral_stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id       INTEGER NOT NULL REFERENCES devices(id) ON DELETE CASCADE,
    timestamp       TEXT    NOT NULL,                    -- ISO-8601
    device_type     TEXT    NOT NULL,                    -- Predicted device type at this time
    confidence      REAL    NOT NULL,
    feature_vector  TEXT    NOT NULL,                    -- JSON-encoded dict of feature name → value
    src_ip          TEXT    DEFAULT '',
    dst_ip          TEXT    DEFAULT ''
);

-- Index for fast device history lookup
CREATE INDEX IF NOT EXISTS idx_behavioral_device_id
    ON behavioral_stats(device_id);

CREATE INDEX IF NOT EXISTS idx_behavioral_timestamp
    ON behavioral_stats(timestamp);

-- ─────────────────────────────────────────────────────────────────────────────
-- alerts: Anomaly event log (addresses Research Gap G4)
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,                -- ISO-8601
    device_id       INTEGER REFERENCES devices(id),  -- NULL if device is new/unknown
    mac_address     TEXT    DEFAULT '',
    ip_address      TEXT    DEFAULT '',
    alert_type      TEXT    NOT NULL,                -- e.g. NEW_DEVICE, TYPE_MISMATCH, LOW_CONFIDENCE, BEHAVIORAL_DRIFT
    severity        TEXT    NOT NULL DEFAULT 'MEDIUM', -- LOW, MEDIUM, HIGH
    description     TEXT    NOT NULL,
    predicted_type  TEXT    DEFAULT '',
    registered_type TEXT    DEFAULT '',
    confidence      REAL    DEFAULT NULL,
    resolved        INTEGER NOT NULL DEFAULT 0,      -- 0=open, 1=resolved
    resolved_at     TEXT    DEFAULT NULL
);

CREATE INDEX IF NOT EXISTS idx_alerts_timestamp
    ON alerts(timestamp);

CREATE INDEX IF NOT EXISTS idx_alerts_device_id
    ON alerts(device_id);

CREATE INDEX IF NOT EXISTS idx_alerts_resolved
    ON alerts(resolved);
