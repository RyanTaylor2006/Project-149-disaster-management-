"""Local demo operator dependency; this project does not require sign-in."""

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User

LOCAL_OPERATOR_EMAIL = "local-operator@responda.local"


def get_current_user(db: Session = Depends(get_db)) -> User:
    """Return one local operator record for all demo operations.

    This is intentionally not authentication. It only supplies the operator ID
    required by the existing database relationships and report ownership logic.
    Do not expose this configuration as a public production service.
    """
    operator = db.scalar(select(User).where(User.email == LOCAL_OPERATOR_EMAIL))
    if operator is None:
        operator = User(email=LOCAL_OPERATOR_EMAIL, full_name="Local Operator")
        db.add(operator)
        db.commit()
        db.refresh(operator)
    return operator
