from sqlalchemy import inspect, text
from sqlmodel import SQLModel

from database import engine, init_db

print("Connected to:", engine.url.render_as_string(hide_password=True))
print("Models registered:", list(SQLModel.metadata.tables))

init_db()

print("Tables in DB:", inspect(engine).get_table_names())
with engine.connect() as conn:
    print("Database name:", conn.execute(text("select current_database()")).scalar())