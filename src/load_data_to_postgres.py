
# ============================================================
# MERCHANTGUARD - DATA LOADING PIPELINE
# ============================================================
# Purpose:
# This script imports the Bank Account Fraud dataset (Base.csv)
# into a PostgreSQL database for further analysis using SQL.
#
# Database : merchant_risk_db
# Table    : raw_applications
# Source   : data/raw/Base.csv
#
# The PostgreSQL COPY command is used for efficient bulk
# importing of the large dataset.
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import psycopg

from getpass import getpass
from pathlib import Path


# pandas:
# Used to read the CSV file and inspect its column structure.
#
# psycopg:
# Provides a connection between Python and PostgreSQL.
#
# getpass:
# Securely accepts the PostgreSQL password without displaying
# the password while the user types it.
#
# Path:
# Helps locate and verify the CSV file.


# ------------------------------------------------------------
# 2. DEFINE THE CSV FILE LOCATION
# ------------------------------------------------------------

# Specify the location of the original dataset relative to
# the main MerchantGuard project directory.

file_path = Path("data/raw/Base.csv")

print("Checking CSV file...")


# Check whether the dataset exists before starting the import.
# If the file is missing, stop execution and display an error.

if not file_path.exists():
    raise FileNotFoundError(file_path)


# ------------------------------------------------------------
# 3. VERIFY THE CSV STRUCTURE
# ------------------------------------------------------------

# Read only the first 5 rows.
# This is a quick way to inspect the dataset without loading
# the complete million-row file into memory.

df = pd.read_csv(file_path, nrows=5)

# Extract the column names from the CSV.
# These columns will be used when creating the database table.

columns = list(df.columns)

print("CSV structure verified:", len(columns), "columns")


# ------------------------------------------------------------
# 4. COLLECT POSTGRESQL CREDENTIALS
# ------------------------------------------------------------

# Ask the user for the PostgreSQL password.
# getpass prevents the password from appearing on the screen.

password = getpass("Enter PostgreSQL password: ")


# ------------------------------------------------------------
# 5. CONNECT TO POSTGRESQL
# ------------------------------------------------------------

try:

    # Establish a connection to the local PostgreSQL server.
    # The connection is made to the MerchantGuard database.

    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname="merchant_risk_db",
        user="postgres",
        password=password
    ) as conn:

        # Create a cursor to execute PostgreSQL commands.

        with conn.cursor() as cur:

            # ------------------------------------------------
            # 6. CREATE THE DATABASE TABLE STRUCTURE
            # ------------------------------------------------

            # Read the complete CSV temporarily so that pandas
            # can infer the data types of its columns.

            full_df = pd.read_csv(file_path)

            # Import SQLAlchemy tools to create the table using
            # the inferred CSV column names and data types.

            from sqlalchemy import create_engine, URL

            # Build the PostgreSQL connection URL.
            # URL.create safely handles special characters
            # in the database password.

            engine_url = URL.create(
                "postgresql+psycopg",
                username="postgres",
                password=password,
                host="localhost",
                port=5432,
                database="merchant_risk_db"
            )

            # Create a SQLAlchemy engine for database operations.

            engine = create_engine(engine_url)

            # Create an empty PostgreSQL table using the CSV
            # column structure and inferred data types.
            #
            # head(0) selects zero data rows but retains all
            # column names and their data types.
            #
            # if_exists="replace" means an existing table with
            # the same name will be dropped and recreated.
            #
            # IMPORTANT:
            # Running this script again will replace the existing
            # raw_applications table and its contents.

            full_df.head(0).to_sql(
                "raw_applications",
                engine,
                if_exists="replace",
                index=False
            )

            # Close the SQLAlchemy engine after table creation.

            engine.dispose()

            # Release the memory occupied by the complete CSV.
            # The table structure has already been created.

            del full_df


            # ------------------------------------------------
            # 7. IMPORT CSV DATA USING POSTGRESQL COPY
            # ------------------------------------------------

            # COPY is PostgreSQL's bulk-loading command.
            # It is generally much faster than inserting records
            # one at a time for large datasets.

            with cur.copy(
                "COPY raw_applications FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
            ) as copy:

                # Open the original CSV file in read mode.
                # UTF-8 supports the dataset's text encoding.

                with open(
                    file_path,
                    "r",
                    encoding="utf-8"
                ) as csv_file:

                    # Read the CSV in 1 MB chunks.
                    # This avoids loading the entire file into
                    # memory again during the COPY operation.

                    while chunk := csv_file.read(1024 * 1024):

                        # Send each chunk to PostgreSQL's COPY
                        # operation for bulk insertion.

                        copy.write(chunk)


        # Commit the transaction so that the imported records
        # are permanently saved in the database.

        conn.commit()


    # --------------------------------------------------------
    # 8. CONFIRM SUCCESSFUL IMPORT
    # --------------------------------------------------------

    print("Import completed successfully!")


    # --------------------------------------------------------
    # 9. VERIFY THE NUMBER OF IMPORTED RECORDS
    # --------------------------------------------------------

    # Open a new database connection to verify that all rows
    # were successfully imported into raw_applications.

    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname="merchant_risk_db",
        user="postgres",
        password=password
    ) as conn:

        with conn.cursor() as cur:

            # COUNT(*) returns the total number of records
            # currently stored in the PostgreSQL table.

            cur.execute(
                "SELECT COUNT(*) FROM raw_applications"
            )

            # Fetch the query result and display the row count.

            print("Records imported:", cur.fetchone()[0])


# ------------------------------------------------------------
# 10. ERROR HANDLING
# ------------------------------------------------------------

except Exception as error:

    # If an error occurs during connection, table creation
    # or data import, display the error for troubleshooting.

    print("Import failed:", error)


# ============================================================
# END OF MERCHANTGUARD DATA LOADING PIPELINE
# ============================================================
