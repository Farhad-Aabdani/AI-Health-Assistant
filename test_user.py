from src.database import create_user, login_user

username = "sohail"

user_id = create_user(username, "test123") or login_user(username, "test123")

print("User created successfully!")
print("Username:", username)
print("User ID:", user_id)