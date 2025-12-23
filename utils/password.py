from core.security import hash_password


def generate_password_hash(password: str) -> str:
    return hash_password(password)
