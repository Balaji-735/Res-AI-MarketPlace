import datetime
import hashlib
import os
import secrets
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "marketplace.db")
PBKDF2_ITERATIONS = int(os.getenv("MARKETPLACE_PBKDF2_ITERATIONS", "200000"))


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


@dataclass
class PurchaseTokenRecord:
    purchase_id: int
    user_id: int
    agent_id: str
    token_prefix: str
    is_active: bool
    expires_at: Optional[str]


class MarketplaceStore:
    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.init_db()
        self.seed_demo_data()

    def init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS workplaces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    workplace_id INTEGER,
                    password_salt TEXT,
                    password_hash TEXT,
                    role TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._ensure_user_columns(cur)
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS purchases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    agent_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS access_tokens (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    purchase_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    agent_id TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    token_prefix TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    FOREIGN KEY (purchase_id) REFERENCES purchases(id),
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    session_hash TEXT NOT NULL UNIQUE,
                    session_prefix TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def seed_demo_data(self) -> None:
        if str(os.getenv("SEED_DEMO_USERS", "false")).lower() not in {"1", "true", "yes"}:
            return

        demo_workplace = os.getenv("DEMO_WORKPLACE_NAME", "demo")
        demo_password = os.getenv("DEMO_PASSWORD", "password")
        now = utc_now_iso()
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            workplace_id = self._get_or_create_workplace(cur, demo_workplace, now)
            seeded_users = [
                ("alice", "Alice Buyer", "member"),
                ("bob", "Bob Buyer", "member"),
                ("admin", "Admin User", "admin"),
            ]
            for username, display_name, role in seeded_users:
                self._create_user_if_missing(cur, username, display_name, demo_password, workplace_id, role, now)
            conn.commit()
        finally:
            conn.close()

    def list_demo_users(self) -> List[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT id, username, display_name FROM users ORDER BY id")
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def get_user_by_username(self, username: str) -> Optional[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT id, username, display_name, workplace_id, role, created_at
                FROM users
                WHERE username = ?
                """,
                (username,),
            )
            row = cur.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT id, username, display_name, workplace_id, role, created_at
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            )
            row = cur.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_workplace_by_id(self, workplace_id: int) -> Optional[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT id, name, created_at FROM workplaces WHERE id = ?", (workplace_id,))
            row = cur.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def create_workplace(self, name: str) -> Dict[str, object]:
        now = utc_now_iso()
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO workplaces (name, created_at)
                VALUES (?, ?)
                """,
                (name, now),
            )
            workplace_id = int(cur.lastrowid)
            conn.commit()
            return {"id": workplace_id, "name": name, "created_at": now}
        finally:
            conn.close()

    def create_user(
        self,
        username: str,
        display_name: str,
        password: str,
        workplace_id: Optional[int],
        role: str = "member",
    ) -> Dict[str, object]:
        now = utc_now_iso()
        salt_hex, hash_hex = self._hash_password(password)
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO users (username, display_name, workplace_id, password_salt, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (username, display_name, workplace_id, salt_hex, hash_hex, role, now),
            )
            user_id = int(cur.lastrowid)
            conn.commit()
            return {
                "id": user_id,
                "username": username,
                "display_name": display_name,
                "workplace_id": workplace_id,
                "role": role,
                "created_at": now,
            }
        finally:
            conn.close()

    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT id, username, display_name, workplace_id, role, password_salt, password_hash, created_at
                FROM users
                WHERE username = ?
                """,
                (username,),
            )
            row = cur.fetchone()
            if not row:
                return None
            salt_hex = str(row["password_salt"] or "")
            hash_hex = str(row["password_hash"] or "")
            if not salt_hex or not hash_hex:
                return None
            if not self._verify_password(password, salt_hex, hash_hex):
                return None
            return {
                "id": int(row["id"]),
                "username": str(row["username"]),
                "display_name": str(row["display_name"]),
                "workplace_id": int(row["workplace_id"]) if row["workplace_id"] is not None else None,
                "role": str(row["role"] or "member"),
                "created_at": str(row["created_at"]),
            }
        finally:
            conn.close()

    def create_session(self, user_id: int, expires_at: Optional[str] = None) -> Dict[str, object]:
        now = utc_now_iso()
        raw_token = secrets.token_urlsafe(32)
        token_hash = self._hash_token(raw_token)
        token_prefix = raw_token[:8]
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO sessions (user_id, session_hash, session_prefix, is_active, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, token_hash, token_prefix, 1, now, expires_at),
            )
            conn.commit()
            return {
                "user_id": user_id,
                "session_token": raw_token,
                "session_prefix": token_prefix,
                "created_at": now,
                "expires_at": expires_at,
            }
        finally:
            conn.close()

    def get_user_by_session(self, raw_session_token: str) -> Optional[Dict[str, object]]:
        token_hash = self._hash_token(raw_session_token)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT s.user_id, s.is_active, s.expires_at
                FROM sessions s
                WHERE s.session_hash = ?
                """,
                (token_hash,),
            )
            session_row = cur.fetchone()
            if not session_row:
                return None
            if not bool(session_row["is_active"]):
                return None
            expires_at = str(session_row["expires_at"]) if session_row["expires_at"] else ""
            if expires_at and expires_at < utc_now_iso():
                return None
            return self.get_user_by_id(int(session_row["user_id"]))
        finally:
            conn.close()

    def deactivate_session(self, raw_session_token: str) -> None:
        token_hash = self._hash_token(raw_session_token)
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute("UPDATE sessions SET is_active = 0 WHERE session_hash = ?", (token_hash,))
            conn.commit()
        finally:
            conn.close()

    def create_purchase(self, user_id: int, agent_id: str, expires_at: Optional[str] = None) -> Dict[str, object]:
        now = utc_now_iso()
        raw_token = secrets.token_urlsafe(32)
        token_hash = self._hash_token(raw_token)
        token_prefix = raw_token[:8]

        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO purchases (user_id, agent_id, status, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, agent_id, "active", now),
            )
            purchase_id = int(cur.lastrowid)
            cur.execute(
                """
                INSERT INTO access_tokens (
                    purchase_id, user_id, agent_id, token_hash, token_prefix, is_active, created_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (purchase_id, user_id, agent_id, token_hash, token_prefix, 1, now, expires_at),
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "purchase_id": purchase_id,
            "agent_id": agent_id,
            "user_id": user_id,
            "access_token": raw_token,
            "token_prefix": token_prefix,
            "expires_at": expires_at,
        }

    def list_purchases_for_user(self, user_id: int) -> List[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT
                    p.id AS purchase_id,
                    p.agent_id,
                    p.status,
                    p.created_at,
                    t.token_prefix,
                    t.is_active,
                    t.expires_at
                FROM purchases p
                JOIN access_tokens t ON t.purchase_id = p.id
                WHERE p.user_id = ?
                ORDER BY p.created_at DESC, p.id DESC
                """,
                (user_id,),
            )
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def user_has_active_purchase(self, user_id: int, agent_id: str) -> bool:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT 1
                FROM purchases p
                JOIN access_tokens t ON t.purchase_id = p.id
                WHERE p.user_id = ?
                  AND p.agent_id = ?
                  AND p.status = 'active'
                  AND t.is_active = 1
                LIMIT 1
                """,
                (user_id, agent_id),
            )
            return cur.fetchone() is not None
        finally:
            conn.close()

    def get_latest_active_purchase_id(self, user_id: int, agent_id: str) -> Optional[int]:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT p.id
                FROM purchases p
                JOIN access_tokens t ON t.purchase_id = p.id
                WHERE p.user_id = ?
                  AND p.agent_id = ?
                  AND p.status = 'active'
                  AND t.is_active = 1
                ORDER BY p.created_at DESC, p.id DESC
                LIMIT 1
                """,
                (user_id, agent_id),
            )
            row = cur.fetchone()
            return int(row[0]) if row and row[0] is not None else None
        finally:
            conn.close()

    def validate_agent_token(self, agent_id: str, raw_token: str) -> Optional[PurchaseTokenRecord]:
        token_hash = self._hash_token(raw_token)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT purchase_id, user_id, agent_id, token_prefix, is_active, expires_at
                FROM access_tokens
                WHERE agent_id = ? AND token_hash = ?
                """,
                (agent_id, token_hash),
            )
            row = cur.fetchone()
            if not row:
                return None
            record = PurchaseTokenRecord(
                purchase_id=int(row["purchase_id"]),
                user_id=int(row["user_id"]),
                agent_id=str(row["agent_id"]),
                token_prefix=str(row["token_prefix"]),
                is_active=bool(row["is_active"]),
                expires_at=str(row["expires_at"]) if row["expires_at"] else None,
            )
            if not record.is_active:
                return None
            if record.expires_at and record.expires_at < utc_now_iso():
                return None
            return record
        finally:
            conn.close()

    def deactivate_purchase(self, purchase_id: int) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute("UPDATE purchases SET status = 'revoked' WHERE id = ?", (purchase_id,))
            cur.execute("UPDATE access_tokens SET is_active = 0 WHERE purchase_id = ?", (purchase_id,))
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _hash_token(raw_token: str) -> str:
        return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    @staticmethod
    def _hash_password(password: str) -> Tuple[str, str]:
        salt = secrets.token_bytes(16)
        derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
        return salt.hex(), derived.hex()

    @staticmethod
    def _verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
        try:
            salt = bytes.fromhex(salt_hex)
        except ValueError:
            return False
        derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
        return secrets.compare_digest(derived.hex(), expected_hash_hex)

    @staticmethod
    def _ensure_user_columns(cur: sqlite3.Cursor) -> None:
        cur.execute("PRAGMA table_info(users)")
        existing = {row[1] for row in cur.fetchall()}  # (cid, name, type, notnull, dflt_value, pk)
        desired = {
            "workplace_id": "INTEGER",
            "password_salt": "TEXT",
            "password_hash": "TEXT",
            "role": "TEXT",
        }
        for column, col_type in desired.items():
            if column in existing:
                continue
            cur.execute(f"ALTER TABLE users ADD COLUMN {column} {col_type}")

    @staticmethod
    def _get_or_create_workplace(cur: sqlite3.Cursor, name: str, now: str) -> int:
        cur.execute("SELECT id FROM workplaces WHERE name = ?", (name,))
        row = cur.fetchone()
        if row and row[0] is not None:
            return int(row[0])
        cur.execute("INSERT INTO workplaces (name, created_at) VALUES (?, ?)", (name, now))
        return int(cur.lastrowid)

    def _create_user_if_missing(
        self,
        cur: sqlite3.Cursor,
        username: str,
        display_name: str,
        password: str,
        workplace_id: int,
        role: str,
        now: str,
    ) -> None:
        cur.execute("SELECT id FROM users WHERE username = ?", (username,))
        existing = cur.fetchone()
        if existing:
            return
        salt_hex, hash_hex = self._hash_password(password)
        cur.execute(
            """
            INSERT INTO users (username, display_name, workplace_id, password_salt, password_hash, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (username, display_name, workplace_id, salt_hex, hash_hex, role, now),
        )
