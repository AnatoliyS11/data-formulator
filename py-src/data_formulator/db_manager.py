"""Database Connection Manager for Data Formulator.

This module provides a centralized database connection management system for the
Data Formulator application. It handles session-based DuckDB connections, ensuring
that each user session has its own isolated database file while managing connection
lifecycle and cleanup.

Key Features:
    - Session-based database isolation: Each session gets its own DuckDB file
    - Connection pooling via context managers for safe resource management
    - Automatic database file creation and persistence
    - Configurable storage location via environment variables

Environment Variables:
    LOCAL_DB_DIR: Optional directory path for storing session database files.
                 If not set, falls back to system temp directory.

Typical Usage:
    from data_formulator.db_manager import db_manager

    # Using context manager (recommended)
    with db_manager.connection('session_123') as conn:
        result = conn.execute('SELECT * FROM my_table').fetchall()

    # Connection is automatically closed after the with block

Author: Microsoft Corporation
License: MIT License
"""

import duckdb
import pandas as pd
from typing import Dict
import tempfile
import os
from contextlib import contextmanager
from dotenv import load_dotenv

class DuckDBManager:
    """Manages DuckDB connections with session-based isolation.

    This class provides a centralized manager for DuckDB database connections,
    ensuring that each user session maintains its own isolated database file.
    It handles connection lifecycle, file path management, and provides both
    context manager and direct connection access patterns.

    The manager automatically creates database files on first access and reuses
    them for subsequent connections within the same session. Database files are
    named using the pattern 'df_{session_id}.duckdb' and stored in either a
    configured directory or the system temp directory.

    Thread Safety:
        This class is NOT thread-safe. If using in a multi-threaded environment,
        external synchronization is required when accessing the same session_id
        from multiple threads.

    Attributes:
        _db_files (Dict[str, str]): Internal mapping of session IDs to database file paths.
        _local_db_dir (str): Base directory for storing database files. May be None.

    Examples:
        >>> # Initialize the manager
        >>> manager = DuckDBManager(local_db_dir='/path/to/db/storage')
        >>>
        >>> # Recommended: Use context manager for automatic cleanup
        >>> with manager.connection('user_session_123') as conn:
        ...     conn.execute('CREATE TABLE users (id INTEGER, name VARCHAR)')
        ...     conn.execute('INSERT INTO users VALUES (1, "Alice")')
        ...     result = conn.execute('SELECT * FROM users').fetchdf()
        >>>
        >>> # Connection is automatically closed after the with block
        >>>
        >>> # Direct access (requires manual cleanup)
        >>> conn = manager.get_connection('user_session_123')
        >>> try:
        ...     result = conn.execute('SELECT * FROM users').fetchdf()
        ... finally:
        ...     conn.close()

    See Also:
        - DuckDB Python API: https://duckdb.org/docs/api/python/overview
        - Context Managers: https://docs.python.org/3/library/contextlib.html
    """

    def __init__(self, local_db_dir: str):
        """Initialize the DuckDB manager with a storage directory.

        Args:
            local_db_dir (str): Directory path where session database files will be stored.
                               Can be None, in which case the system temp directory is used.
                               If the provided directory doesn't exist, falls back to temp dir.

        Note:
            The directory is validated during connection creation, not during initialization.
            Invalid directories will fall back to the system temp directory automatically.
        """
        # Store session db file paths
        self._db_files: Dict[str, str] = {}
        self._local_db_dir: str = local_db_dir

    @contextmanager
    def connection(self, session_id: str):
        """Get a DuckDB connection as a context manager with automatic cleanup.

        This method is the RECOMMENDED way to obtain database connections. It provides
        automatic connection cleanup via Python's context manager protocol, ensuring
        connections are properly closed even if exceptions occur.

        The connection is created or retrieved based on the session_id. If this is the
        first connection for a given session_id, a new database file is created. Subsequent
        connections with the same session_id will reuse the existing database file.

        Args:
            session_id (str): Unique identifier for the user session. This determines which
                             database file to connect to. Session IDs should be unique per
                             user session to ensure data isolation.

        Yields:
            duckdb.DuckDBPyConnection: An open DuckDB connection ready for use. The connection
                                       will be automatically closed when exiting the context.

        Raises:
            Exception: May raise various exceptions from DuckDB if connection fails,
                      database is corrupted, or disk space is insufficient.

        Examples:
            >>> # Basic usage with auto-cleanup
            >>> with db_manager.connection('session_abc123') as conn:
            ...     result = conn.execute('SELECT * FROM my_table').fetchdf()
            ...     print(result)
            >>>
            >>> # Connection is closed automatically, even if an exception occurs
            >>> try:
            ...     with db_manager.connection('session_xyz789') as conn:
            ...         conn.execute('CREATE TABLE test (id INT)')
            ...         raise ValueError("Something went wrong")
            ... except ValueError:
            ...     pass  # Connection is still closed properly
            >>>
            >>> # Multiple operations in one session
            >>> with db_manager.connection('session_123') as conn:
            ...     conn.execute('CREATE TABLE users (id INT, name VARCHAR)')
            ...     conn.execute('INSERT INTO users VALUES (1, "Alice"), (2, "Bob")')
            ...     users = conn.execute('SELECT * FROM users').fetchdf()

        Note:
            - Always prefer this method over get_connection() for better resource management
            - The same session_id will always connect to the same database file
            - Database files persist across connection open/close cycles
            - Connections are NOT pooled; each context creates a new connection to the file

        See Also:
            get_connection: For direct connection access (requires manual cleanup)
        """
        conn = None
        try:
            conn = self.get_connection(session_id)
            yield conn
        finally:
            if conn:
                conn.close()
    
    def get_connection(self, session_id: str) -> duckdb.DuckDBPyConnection:
        """Get or create a DuckDB connection for a specific session.

        This method provides direct access to a DuckDB connection. Unlike the connection()
        context manager, this method does NOT automatically close the connection, so callers
        are responsible for cleanup. It's recommended to use the connection() context manager
        instead unless you have specific requirements for manual connection management.

        The method implements a two-stage process:
        1. File Path Resolution: Determines the database file path for the session
           - If first connection: creates new file path and stores it
           - If subsequent connection: retrieves existing file path
        2. Connection Creation: Creates a fresh connection to the database file

        Args:
            session_id (str): Unique identifier for the user session. Used to determine
                             which database file to connect to. Must be non-empty.

        Returns:
            duckdb.DuckDBPyConnection: An open DuckDB connection to the session's database file.
                                       IMPORTANT: Caller is responsible for closing this connection.

        Raises:
            duckdb.Error: If DuckDB fails to create the connection (e.g., file permissions,
                         corrupted database, insufficient disk space).
            OSError: If there are filesystem-level issues accessing the database directory.

        Database File Naming Convention:
            Database files follow the pattern: 'df_{session_id}.duckdb'
            Example: session_id='abc123' -> 'df_abc123.duckdb'

        Directory Selection Logic:
            1. Use self._local_db_dir if set and exists
            2. Otherwise fall back to system temp directory (via tempfile.gettempdir())
            3. If configured directory doesn't exist, fall back to temp directory

        Examples:
            >>> # Direct usage (requires manual cleanup)
            >>> conn = db_manager.get_connection('session_123')
            >>> try:
            ...     result = conn.execute('SELECT * FROM my_table').fetchdf()
            ...     print(result)
            ... finally:
            ...     conn.close()  # MUST close manually
            >>>
            >>> # Better: Use context manager instead
            >>> with db_manager.connection('session_123') as conn:
            ...     result = conn.execute('SELECT * FROM my_table').fetchdf()

        Implementation Notes:
            - Each call creates a NEW connection object, even for the same session_id
            - The database FILE is reused, but the CONNECTION is fresh
            - Print statements are used for debugging/logging connection lifecycle
            - File paths are cached in self._db_files for session lifetime

        See Also:
            connection: Recommended context manager method with automatic cleanup

        Warning:
            Forgetting to close connections can lead to resource leaks and file locks.
            Always use try/finally blocks or prefer the connection() context manager.
        """
        # Get or create the db file path for this session
        if session_id not in self._db_files or self._db_files[session_id] is None:
            db_dir = self._local_db_dir if self._local_db_dir else tempfile.gettempdir()
            if not os.path.exists(db_dir):
                db_dir = tempfile.gettempdir()
            db_file = os.path.join(db_dir, f"df_{session_id}.duckdb")
            print(f"=== Creating new db file: {db_file}")
            self._db_files[session_id] = db_file
        else:
            print(f"=== Using existing db file: {self._db_files[session_id]}")
            db_file = self._db_files[session_id]

        # Create a fresh connection to the database file
        conn = duckdb.connect(database=db_file)

        return conn

# Load environment variables from .env file
env = load_dotenv()

# Initialize the global DB manager instance
# This is a singleton instance used throughout the application.
# All modules should import and use this instance rather than creating their own.
#
# Configuration:
#   - LOCAL_DB_DIR: Environment variable to specify database storage directory
#                   Falls back to system temp directory if not set or invalid
#
# Usage:
#   from data_formulator.db_manager import db_manager
#
#   with db_manager.connection(session_id) as conn:
#       # Use connection
#       pass
db_manager = DuckDBManager(
    local_db_dir=os.getenv('LOCAL_DB_DIR')
)