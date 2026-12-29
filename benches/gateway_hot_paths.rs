use std::hint::black_box;
use std::sync::Arc;

use criterion::{Criterion, criterion_group, criterion_main};
use superglue::fixture::Fixture as _;
use superglue::gateway::{CreateProfileParams, Database, ProfileRouteStep};

fn setup_gateway_db() -> (tempfile::TempDir, Database, Vec<String>) {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("bench.db")).or_fail();
    let budget = db.create_budget(1000.0, 86400, true).or_fail();
    let profile = db
        .create_profile(CreateProfileParams {
            name: "bench-profile",
            description: None,
            allowed_models: &["openai:*".to_string()],
            routes: &[ProfileRouteStep {
                model: "openai:gpt-4o-mini".to_string(),
                until_usd: None,
                reasoning_effort: None,
            }],
            budget_id: Some(&budget.id),
            max_reasoning_effort: None,
            enabled: true,
        })
        .or_fail();

    let mut user_ids = Vec::with_capacity(500);
    for i in 0..500 {
        let uid = format!("user-{i:04}");
        db.create_user(&uid, Some(&uid), Some(&profile.id))
            .or_fail();
        user_ids.push(uid);
    }
    (dir, db, user_ids)
}

fn bench_gateway_sqlite(c: &mut Criterion) {
    let (_dir, db, user_ids) = setup_gateway_db();
    let db = Arc::new(db);

    let mut group = c.benchmark_group("gateway_sqlite");
    group.bench_function("active_chat_route_500_users", |b| {
        let mut idx = 0usize;
        b.iter(|| {
            let uid = &user_ids[idx % user_ids.len()];
            idx += 1;
            black_box(db.active_chat_route(black_box(uid)).or_fail())
        });
    });

    group.bench_function("concurrent_readers_4_threads", |b| {
        b.iter(|| {
            std::thread::scope(|s| {
                for uid in user_ids.iter().take(4) {
                    let db = Arc::clone(&db);
                    s.spawn(move || {
                        for _ in 0..25 {
                            black_box(db.active_chat_route(uid).or_fail());
                        }
                    });
                }
            });
        });
    });

    group.finish();
}

criterion_group!(benches, bench_gateway_sqlite);
criterion_main!(benches);
