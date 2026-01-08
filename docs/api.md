# API Reference

## Authentication

All API endpoints require authentication via Bearer token.

### POST /api/auth/login
- Body: { email, password }
- Returns: { token, user }

### POST /api/auth/register
- Body: { email, password, name }
- Returns: { token, user }

## Users

### GET /api/users/:id
- Returns user profile
- Requires: authenticated

### PUT /api/users/:id
- Update user profile
- Body: { name, avatar }
- Requires: authenticated, owner
