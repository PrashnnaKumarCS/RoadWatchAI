"""
RoadWatch AI - Database Management Module
Handles SQLite operations for persisting video analysis summaries
and associated risk events using parameterized SQL queries.
"""

from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Optional

# Concept: Dataclass import for type hinting
from risk_analysis import RiskEvent

# Default path for the SQLite database
DEFAULT_DB_PATH = Path("database/roadwatch.db")


# Concept: Object-Oriented Programming (OOP) encapsulating database operations
class DatabaseManager:
    """Manages SQLite tables, atomic transactions, and queries for RoadWatch AI."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        """Initialize database manager and ensure storage directory exists.

        Args:
            db_path: Path to the SQLite database file.
        """
        # Concept: File handling (ensuring target directory exists)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create and return a configured SQLite connection.

        Returns:
            sqlite3.Connection with row_factory and foreign keys enabled.
        """
        # Concept: Database connectivity using standard library sqlite3
        conn = sqlite3.connect(str(self.db_path))
        # Concept: sqlite3.Row enables dict-like key access for query results
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        """Create 'analyses' and 'risk_events' tables if they do not exist."""
        # Concept: Exception handling for database schema initialization
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()

                # Table 1: Overall analysis summary
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analyses (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        analysed_at TEXT NOT NULL,
                        video_filename TEXT NOT NULL,
                        total_frames_processed INTEGER NOT NULL,
                        total_vehicles INTEGER NOT NULL,
                        total_pedestrians INTEGER NOT NULL,
                        car_count INTEGER NOT NULL DEFAULT 0,
                        motorcycle_count INTEGER NOT NULL DEFAULT 0,
                        bus_count INTEGER NOT NULL DEFAULT 0,
                        truck_count INTEGER NOT NULL DEFAULT 0,
                        bicycle_count INTEGER NOT NULL DEFAULT 0,
                        low_risk_count INTEGER NOT NULL DEFAULT 0,
                        medium_risk_count INTEGER NOT NULL DEFAULT 0,
                        high_risk_count INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )

                # Table 2: Detailed risk events linked by foreign key
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS risk_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        analysis_id INTEGER NOT NULL,
                        frame_number INTEGER NOT NULL,
                        timestamp_sec REAL NOT NULL,
                        pedestrian_id INTEGER NOT NULL,
                        vehicle_id INTEGER NOT NULL,
                        vehicle_type TEXT NOT NULL,
                        risk_level TEXT NOT NULL,
                        distance_metric REAL NOT NULL,
                        reason TEXT NOT NULL,
                        FOREIGN KEY (analysis_id) REFERENCES analyses (id)
                            ON DELETE CASCADE
                    );
                    """
                )
        except sqlite3.Error as exc:
            raise RuntimeError(
                f"Failed to initialize SQLite database tables: {exc}"
            ) from exc
        finally:
            conn.close()

    def save_analysis(
        self,
        analysis_data: dict[str, Any],
        risk_events: list[RiskEvent],
    ) -> int:
        """Atomically save analysis summary and associated risk events.

        Args:
            analysis_data: Dictionary containing video name and object counts.
            risk_events: List of RiskEvent instances detected during analysis.

        Returns:
            The generated integer analysis_id.
        """
        # Concept: Exception handling and atomic transaction guarantees
        conn = self._get_connection()
        try:
            # Concept: Context manager 'with conn:' commits or rolls back on error
            with conn:
                cursor = conn.cursor()

                # Concept: Parameterized queries using '?' prevent SQL injection
                analysed_at = analysis_data.get(
                    "analysed_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                )

                cursor.execute(
                    """
                    INSERT INTO analyses (
                        analysed_at, video_filename, total_frames_processed,
                        total_vehicles, total_pedestrians, car_count,
                        motorcycle_count, bus_count, truck_count, bicycle_count,
                        low_risk_count, medium_risk_count, high_risk_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        analysed_at,
                        analysis_data.get("video_filename", "unknown.mp4"),
                        analysis_data.get("total_frames_processed", 0),
                        analysis_data.get("total_vehicles", 0),
                        analysis_data.get("total_pedestrians", 0),
                        analysis_data.get("car_count", 0),
                        analysis_data.get("motorcycle_count", 0),
                        analysis_data.get("bus_count", 0),
                        analysis_data.get("truck_count", 0),
                        analysis_data.get("bicycle_count", 0),
                        analysis_data.get("low_risk_count", 0),
                        analysis_data.get("medium_risk_count", 0),
                        analysis_data.get("high_risk_count", 0),
                    ),
                )

                analysis_id = cursor.lastrowid
                if analysis_id is None:
                    raise sqlite3.OperationalError(
                        "Failed to obtain auto-generated analysis ID."
                    )

                # Concept: List comprehension preparing tuple rows for executemany
                if risk_events:
                    event_rows = [
                        (
                            analysis_id,
                            event.frame_number,
                            event.timestamp_sec,
                            event.pedestrian_id,
                            event.vehicle_id,
                            event.vehicle_type,
                            event.risk_level,
                            event.distance_metric,
                            event.reason,
                        )
                        for event in risk_events
                    ]

                    cursor.executemany(
                        """
                        INSERT INTO risk_events (
                            analysis_id, frame_number, timestamp_sec,
                            pedestrian_id, vehicle_id, vehicle_type,
                            risk_level, distance_metric, reason
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        event_rows,
                    )

            return analysis_id
        except sqlite3.Error as exc:
            raise RuntimeError(
                f"Database error while saving analysis: {exc}"
            ) from exc
        finally:
            conn.close()

    def get_all_analyses(self) -> list[dict[str, Any]]:
        """Fetch all historical analysis runs, latest first.

        Returns:
            List of dictionaries containing analysis records.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM analyses ORDER BY id DESC;"
            )
            rows = cursor.fetchall()
            # Concept: Converting sqlite3.Row objects to standard Python dicts
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise RuntimeError(
                f"Database error while retrieving analyses: {exc}"
            ) from exc
        finally:
            conn.close()

    def get_events_for_analysis(
        self, analysis_id: int
    ) -> list[dict[str, Any]]:
        """Fetch all risk events for a specific analysis run.

        Args:
            analysis_id: Unique ID of the parent analysis.

        Returns:
            List of risk event dictionaries ordered by frame number.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            # Parameterized query with tuple parameter
            cursor.execute(
                """
                SELECT * FROM risk_events
                WHERE analysis_id = ?
                ORDER BY frame_number ASC;
                """,
                (analysis_id,),
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise RuntimeError(
                f"Database error while retrieving risk events: {exc}"
            ) from exc
        finally:
            conn.close()

    def delete_analysis(self, analysis_id: int) -> bool:
        """Delete an analysis and cascade delete its associated events.

        Args:
            analysis_id: ID of the analysis to delete.

        Returns:
            True if a record was deleted, False otherwise.
        """
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute(
                    "DELETE FROM analyses WHERE id = ?;", (analysis_id,)
                )
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise RuntimeError(
                f"Database error while deleting analysis #{analysis_id}: {exc}"
            ) from exc
        finally:
            conn.close()


# Concept: Modular execution entry point for standalone CLI testing
if __name__ == "__main__":
    print("=" * 60)
    print("RoadWatch AI - Database Self-Test (Phase 4)")
    print("=" * 60)

    # Use a dedicated test database to avoid polluting main data
    test_db_file = Path("database/test_roadwatch.db")
    if test_db_file.exists():
        test_db_file.unlink()

    print(f"1. Initializing DatabaseManager at: {test_db_file}")
    db = DatabaseManager(db_path=test_db_file)
    print("   [PASS] Tables created successfully.")

    # Prepare sample analysis data
    sample_analysis = {
        "analysed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "video_filename": "sample_traffic.mp4",
        "total_frames_processed": 300,
        "total_vehicles": 3,
        "total_pedestrians": 2,
        "car_count": 2,
        "motorcycle_count": 0,
        "bus_count": 0,
        "truck_count": 0,
        "bicycle_count": 1,
        "low_risk_count": 2,
        "medium_risk_count": 1,
        "high_risk_count": 1,
    }

    sample_events = [
        RiskEvent(
            frame_number=45,
            timestamp_sec=3.75,
            pedestrian_id=1,
            vehicle_id=5,
            vehicle_type="Car",
            risk_level="Low",
            distance_metric=0.18,
            reason="Cautionary proximity (18.0%) between road users.",
        ),
        RiskEvent(
            frame_number=120,
            timestamp_sec=10.0,
            pedestrian_id=2,
            vehicle_id=5,
            vehicle_type="Car",
            risk_level="High",
            distance_metric=0.045,
            reason="Critical proximity (4.5%) with approaching trajectory.",
        ),
    ]

    print("\n2. Saving atomic analysis with 2 risk events...")
    analysis_id = db.save_analysis(sample_analysis, sample_events)
    print(f"   [PASS] Saved analysis record with ID: {analysis_id}")

    print("\n3. Querying all analyses...")
    all_runs = db.get_all_analyses()
    print(f"   [PASS] Found {len(all_runs)} analysis record(s):")
    for run in all_runs:
        print(f"   - ID #{run['id']}: {run['video_filename']} | "
              f"Vehicles: {run['total_vehicles']}, "
              f"Pedestrians: {run['total_pedestrians']} | "
              f"Date: {run['analysed_at']}")

    print("\n4. Querying risk events for analysis...")
    retrieved_events = db.get_events_for_analysis(analysis_id)
    print(f"   [PASS] Retrieved {len(retrieved_events)} event(s) for Analysis #{analysis_id}:")
    for ev in retrieved_events:
        print(f"   - Frame {ev['frame_number']} ({ev['timestamp_sec']}s): "
              f"{ev['risk_level']} risk with {ev['vehicle_type']} #{ev['vehicle_id']} "
              f"(dist: {ev['distance_metric']})")

    # Clean up test database
    if test_db_file.exists():
        test_db_file.unlink()
    print("\n5. Cleaned up temporary test database.")
    print("=" * 60)
    print("Phase 4 database self-test completed successfully!")
    print("=" * 60)
