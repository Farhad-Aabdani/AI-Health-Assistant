-- adding password column to the existing table
ALTER TABLE users ADD COLUMN password_hash TEXT;
