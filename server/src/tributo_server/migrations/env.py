"""Run platform migrations on the connection supplied by the Server CLI."""

from alembic import context

context.configure(connection=context.config.attributes["connection"])
with context.begin_transaction():
    context.run_migrations()
