import json
import sqlite3
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging
from contextlib import contextmanager

from app.models.schemas import VideoAnalysisResult
from app.core.config import settings

logger = logging.getLogger(__name__)

class ErrorTracker:
    """
    Service for tracking and analyzing error patterns over time.
    Provides insights into common proctoring violations and trends.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.path.join(settings.BASE_DIR, "error_tracking.db")
        self._init_database()

    def _init_database(self):
        """Initialize SQLite database for error tracking."""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                # Create analysis sessions table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS analysis_sessions (
                        id TEXT PRIMARY KEY,
                        video_name TEXT NOT NULL,
                        analysis_timestamp DATETIME NOT NULL,
                        total_duration REAL NOT NULL,
                        genuinity_score REAL NOT NULL,
                        total_penalty REAL NOT NULL,
                        error_count INTEGER NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                # Create errors table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS errors (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        error_type TEXT NOT NULL,
                        from_time REAL NOT NULL,
                        to_time REAL NOT NULL,
                        duration REAL NOT NULL,
                        confidence REAL NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (session_id) REFERENCES analysis_sessions (id)
                    )
                """)

                # Create error statistics table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS error_statistics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        error_type TEXT NOT NULL,
                        count INTEGER NOT NULL,
                        total_time REAL NOT NULL,
                        max_time REAL NOT NULL,
                        penalty REAL NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (session_id) REFERENCES analysis_sessions (id)
                    )
                """)

                # Create indexes for better performance
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_errors_session_id ON errors(session_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_errors_type ON errors(error_type)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_errors_timestamp ON errors(created_at)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_timestamp ON analysis_sessions(created_at)")

                conn.commit()
                logger.info("Error tracking database initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize error tracking database: {e}")
            raise

    @contextmanager
    def _get_db_connection(self):
        """Get database connection with proper error handling."""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Database connection error: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def track_analysis_result(self, analysis_result: VideoAnalysisResult, session_id: str = None) -> str:
        """
        Track analysis result in the database.

        Args:
            analysis_result: VideoAnalysisResult object
            session_id: Optional custom session ID

        Returns:
            str: Session ID for the tracked analysis
        """
        try:
            if session_id is None:
                session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(analysis_result.video_name) % 10000}"

            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                # Insert analysis session
                cursor.execute("""
                    INSERT INTO analysis_sessions
                    (id, video_name, analysis_timestamp, total_duration, genuinity_score, total_penalty, error_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    session_id,
                    analysis_result.video_name,
                    analysis_result.analysis_timestamp,
                    analysis_result.total_duration,
                    analysis_result.genuinity_score,
                    analysis_result.total_penalty,
                    len(analysis_result.detailed_errors)
                ))

                # Insert detailed errors
                for error in analysis_result.detailed_errors:
                    duration = error.to_time - error.from_time
                    cursor.execute("""
                        INSERT INTO errors
                        (session_id, error_type, from_time, to_time, duration, confidence)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        session_id,
                        error.error_type,
                        error.from_time,
                        error.to_time,
                        duration,
                        error.confidence
                    ))

                # Insert error statistics
                for error_type, stats in analysis_result.errors_summary.items():
                    cursor.execute("""
                        INSERT INTO error_statistics
                        (session_id, error_type, count, total_time, max_time, penalty)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        session_id,
                        error_type,
                        stats['count'],
                        stats['total_time'],
                        stats['max_time'],
                        0.0  # Penalty calculation would need to be added
                    ))

                conn.commit()
                logger.info(f"Tracked analysis result for session: {session_id}")
                return session_id

        except Exception as e:
            logger.error(f"Failed to track analysis result: {e}")
            raise

    def get_error_trends(self, days: int = 30) -> Dict:
        """
        Get error trends over the specified number of days.

        Args:
            days: Number of days to analyze

        Returns:
            Dict: Error trends and statistics
        """
        try:
            start_date = datetime.now() - timedelta(days=days)

            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                # Get total sessions
                cursor.execute("""
                    SELECT COUNT(*) as total_sessions
                    FROM analysis_sessions
                    WHERE created_at >= ?
                """, (start_date,))
                total_sessions = cursor.fetchone()['total_sessions']

                # Get error frequency by type
                cursor.execute("""
                    SELECT
                        error_type,
                        COUNT(*) as occurrence_count,
                        AVG(duration) as avg_duration,
                        MAX(duration) as max_duration,
                        SUM(duration) as total_duration
                    FROM errors
                    WHERE created_at >= ?
                    GROUP BY error_type
                    ORDER BY occurrence_count DESC
                """, (start_date,))
                error_frequency = [dict(row) for row in cursor.fetchall()]

                # Get daily error counts
                cursor.execute("""
                    SELECT
                        DATE(created_at) as date,
                        COUNT(*) as error_count,
                        COUNT(DISTINCT session_id) as sessions_with_errors
                    FROM errors
                    WHERE created_at >= ?
                    GROUP BY DATE(created_at)
                    ORDER BY date
                """, (start_date,))
                daily_trends = [dict(row) for row in cursor.fetchall()]

                # Get genuinity score distribution
                cursor.execute("""
                    SELECT
                        CASE
                            WHEN genuinity_score >= 9 THEN 'Excellent (9-10)'
                            WHEN genuinity_score >= 7 THEN 'Good (7-9)'
                            WHEN genuinity_score >= 5 THEN 'Fair (5-7)'
                            WHEN genuinity_score >= 3 THEN 'Poor (3-5)'
                            ELSE 'Very Poor (0-3)'
                        END as score_range,
                        COUNT(*) as count,
                        ROUND(AVG(genuinity_score), 2) as avg_score
                    FROM analysis_sessions
                    WHERE created_at >= ?
                    GROUP BY score_range
                    ORDER BY avg_score DESC
                """, (start_date,))
                score_distribution = [dict(row) for row in cursor.fetchall()]

                return {
                    "period_days": days,
                    "total_sessions": total_sessions,
                    "error_frequency": error_frequency,
                    "daily_trends": daily_trends,
                    "score_distribution": score_distribution,
                    "generated_at": datetime.now().isoformat()
                }

        except Exception as e:
            logger.error(f"Failed to get error trends: {e}")
            raise

    def get_session_details(self, session_id: str) -> Optional[Dict]:
        """
        Get detailed information about a specific analysis session.

        Args:
            session_id: Session ID to retrieve

        Returns:
            Dict: Session details or None if not found
        """
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                # Get session info
                cursor.execute("""
                    SELECT * FROM analysis_sessions WHERE id = ?
                """, (session_id,))
                session = cursor.fetchone()

                if not session:
                    return None

                session_dict = dict(session)

                # Get errors for this session
                cursor.execute("""
                    SELECT * FROM errors WHERE session_id = ? ORDER BY from_time
                """, (session_id,))
                errors = [dict(row) for row in cursor.fetchall()]

                # Get error statistics
                cursor.execute("""
                    SELECT * FROM error_statistics WHERE session_id = ?
                """, (session_id,))
                statistics = [dict(row) for row in cursor.fetchall()]

                session_dict['errors'] = errors
                session_dict['statistics'] = statistics

                return session_dict

        except Exception as e:
            logger.error(f"Failed to get session details for {session_id}: {e}")
            raise

    def get_most_common_errors(self, limit: int = 10) -> List[Dict]:
        """
        Get the most common error types across all sessions.

        Args:
            limit: Number of top errors to return

        Returns:
            List[Dict]: Most common errors with statistics
        """
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT
                        error_type,
                        COUNT(*) as total_occurrences,
                        COUNT(DISTINCT session_id) as sessions_affected,
                        AVG(duration) as avg_duration,
                        MAX(duration) as max_duration,
                        SUM(duration) as total_duration
                    FROM errors
                    GROUP BY error_type
                    ORDER BY total_occurrences DESC
                    LIMIT ?
                """, (limit,))

                return [dict(row) for row in cursor.fetchall()]

        except Exception as e:
            logger.error(f"Failed to get most common errors: {e}")
            raise

    def get_performance_metrics(self, days: int = 30) -> Dict:
        """
        Get overall performance metrics for the specified period.

        Args:
            days: Number of days to analyze

        Returns:
            Dict: Performance metrics
        """
        try:
            start_date = datetime.now() - timedelta(days=days)

            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                # Overall statistics
                cursor.execute("""
                    SELECT
                        COUNT(*) as total_sessions,
                        AVG(genuinity_score) as avg_genuinity_score,
                        AVG(total_penalty) as avg_penalty,
                        AVG(error_count) as avg_errors_per_session,
                        AVG(total_duration) as avg_video_duration
                    FROM analysis_sessions
                    WHERE created_at >= ?
                """, (start_date,))
                overall_stats = dict(cursor.fetchone())

                # Sessions by quality
                cursor.execute("""
                    SELECT
                        SUM(CASE WHEN genuinity_score >= 8 THEN 1 ELSE 0 END) as high_quality,
                        SUM(CASE WHEN genuinity_score >= 5 AND genuinity_score < 8 THEN 1 ELSE 0 END) as medium_quality,
                        SUM(CASE WHEN genuinity_score < 5 THEN 1 ELSE 0 END) as low_quality
                    FROM analysis_sessions
                    WHERE created_at >= ?
                """, (start_date,))
                quality_distribution = dict(cursor.fetchone())

                # Error rate trends
                cursor.execute("""
                    SELECT
                        DATE(created_at) as date,
                        AVG(genuinity_score) as avg_score,
                        AVG(error_count) as avg_errors
                    FROM analysis_sessions
                    WHERE created_at >= ?
                    GROUP BY DATE(created_at)
                    ORDER BY date
                """, (start_date,))
                daily_performance = [dict(row) for row in cursor.fetchall()]

                return {
                    "period_days": days,
                    "overall_statistics": overall_stats,
                    "quality_distribution": quality_distribution,
                    "daily_performance": daily_performance,
                    "generated_at": datetime.now().isoformat()
                }

        except Exception as e:
            logger.error(f"Failed to get performance metrics: {e}")
            raise

    def cleanup_old_data(self, days: int = 90) -> int:
        """
        Clean up old tracking data beyond the specified number of days.

        Args:
            days: Number of days to keep

        Returns:
            int: Number of sessions cleaned up
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=days)

            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                # Get count of sessions to be deleted
                cursor.execute("""
                    SELECT COUNT(*) as count FROM analysis_sessions WHERE created_at < ?
                """, (cutoff_date,))
                sessions_to_delete = cursor.fetchone()['count']

                # Delete old data (cascade will handle related tables)
                cursor.execute("DELETE FROM errors WHERE created_at < ?", (cutoff_date,))
                cursor.execute("DELETE FROM error_statistics WHERE created_at < ?", (cutoff_date,))
                cursor.execute("DELETE FROM analysis_sessions WHERE created_at < ?", (cutoff_date,))

                conn.commit()
                logger.info(f"Cleaned up {sessions_to_delete} old analysis sessions")
                return sessions_to_delete

        except Exception as e:
            logger.error(f"Failed to cleanup old data: {e}")
            raise