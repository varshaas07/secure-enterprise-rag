def can_access(user,chunk):
    """Admin: all. Others: same department (or general) AND level >= chunk min level."""
    if user["role"]=="admin": return True
    if chunk["department"] not in (user["department"],"general"): return False
    return user["level"]>=chunk["min_role_level"]
