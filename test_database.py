from src.database import get_db_connection

try:
    connection = get_db_connection()

    print("connected")
    print("Database :",connection.info.dbname)
    print("User :", connection.info.user)
    print("Host :",connection.info.host)

    connection.close()

    print("connection closed.")

except Exception as error:
    print("failed,\nError :\n",error)