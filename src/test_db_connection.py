
# ============================================================
# MERCHANTGUARD - POSTGRESQL DATABASE CONNECTION TEST
# ============================================================
# Purpose:
# This script verifies that Python can successfully connect
# to the PostgreSQL database used by MerchantGuard.
#
# Database : merchant_risk_db
# Username : postgres
# Host     : localhost
# Port     : 5432
#
# It also retrieves database information to confirm that
# the connection is working correctly.
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

from sqlalchemy import create_engine, URL
from getpass import getpass


# SQLAlchemy:
# Provides tools to establish and manage database connections.
#
# create_engine:
# Creates an engine that manages database connections.
#
# URL:
# Safely constructs the PostgreSQL connection URL, including
# passwords containing special characters.
#
# getpass:
# Securely accepts the database password without displaying
# it while the user types.


# ------------------------------------------------------------
# 2. DEFINE POSTGRESQL CONNECTION DETAILS
# ------------------------------------------------------------

# PostgreSQL username used to access the database.

username = "postgres"

# Request the PostgreSQL password securely.
# The password is not displayed on the terminal.

password = getpass("Enter your PostgreSQL password: ")


# ------------------------------------------------------------
# 3. BUILD THE DATABASE CONNECTION URL
# ------------------------------------------------------------

# Construct the connection URL using the database details.
#
# postgresql+psycopg:
# Specifies PostgreSQL as the database and psycopg as
# the Python database driver.
#
# localhost:
# Indicates that PostgreSQL is running on this computer.
#
# 5432:
# Default PostgreSQL connection port.
#
# merchant_risk_db:
# Name of the database created for the MerchantGuard project.

connection_url = URL.create(
    drivername="postgresql+psycopg",
    username=username,
    password=password,
    host="localhost",
    port=5432,
    database="merchant_risk_db"
)


# ------------------------------------------------------------
# 4. CREATE THE DATABASE ENGINE
# ------------------------------------------------------------

# Create a SQLAlchemy engine using the connection URL.
#
# The engine manages database connections and allows
# Python to execute SQL queries against PostgreSQL.

engine = create_engine(connection_url)


# ------------------------------------------------------------
# 5. TEST THE DATABASE CONNECTION
# ------------------------------------------------------------

try:

    # Open a connection to PostgreSQL.
    # The with statement ensures that the connection is
    # properly closed after the operation.

    with engine.connect() as connection:

        # Execute a SQL query to retrieve information
        # about the current PostgreSQL connection.
        #
        # current_database():
        # Returns the name of the connected database.
        #
        # current_user:
        # Returns the PostgreSQL user currently connected.
        #
        # version():
        # Returns the PostgreSQL server version.

        result = connection.exec_driver_sql("""
            SELECT
                current_database(),
                current_user,
                version();
        """)

        # Fetch the first row returned by the SQL query.

        row = result.fetchone()


        # ----------------------------------------------------
        # 6. DISPLAY CONNECTION DETAILS
        # ----------------------------------------------------

        # Display the connection status and database details
        # so the user can verify that the connection succeeded.

        print("\nPostgreSQL connection successful!")

        print("Database:", row[0])
        print("User:", row[1])
        print("Version:", row[2])


# ------------------------------------------------------------
# 7. HANDLE CONNECTION ERRORS
# ------------------------------------------------------------

except Exception as error:

    # If the connection fails, display an error message.
    #
    # Possible reasons include:
    # - Incorrect database password.
    # - PostgreSQL server is not running.
    # - Incorrect database name.
    # - Incorrect host or port.
    # - Missing Python database driver.

    print("Connection failed!")
    print(error)


# ------------------------------------------------------------
# 8. RELEASE DATABASE RESOURCES
# ------------------------------------------------------------

finally:

    # Dispose of the SQLAlchemy engine after the connection
    # test finishes, releasing its connection resources.

    engine.dispose()


# ============================================================
# END OF MERCHANTGUARD DATABASE CONNECTION TEST
# ============================================================
