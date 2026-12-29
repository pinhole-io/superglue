use super::*;

use crate::fixture::Fixture as _;

#[test]
fn user_create_and_list() {
    let dir = tempfile::tempdir().or_fail();
    let db_path = dir.path().join("cli.db");
    let db = Database::open(&db_path).or_fail();
    db.create_user("alice", Some("Alice"), None).or_fail();
    let users = db.list_users().or_fail();
    assert_eq!(users.len(), 1);
    assert_eq!(users[0].id, "alice");
}
