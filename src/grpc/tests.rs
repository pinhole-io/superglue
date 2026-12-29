use super::*;

use crate::fixture::{Fixture as _, FixtureError as _};

#[test]
fn non_loopback_bind_requires_auth() {
    let public_addr: SocketAddr = "0.0.0.0:50051".parse().or_fail_with("valid addr");
    let loopback_addr: SocketAddr = "127.0.0.1:50051".parse().or_fail_with("valid addr");

    assert!(matches!(
        ensure_grpc_bind_policy(public_addr, false),
        Err(GrpcServeError::NonLoopbackWithoutAuth)
    ));
    assert!(ensure_grpc_bind_policy(public_addr, true).is_ok());
    assert!(ensure_grpc_bind_policy(loopback_addr, false).is_ok());
}

#[test]
fn bearer_interceptor_validates_token_in_constant_time() {
    let secret = SecretString::from("grpc-secret-token");
    let mut interceptor = BearerAuthInterceptor::new(Some(&secret)).or_fail_with("interceptor");

    let mut ok_req = Request::new(());
    ok_req.metadata_mut().insert(
        "authorization",
        "Bearer grpc-secret-token".parse().or_fail_with("header"),
    );
    assert!(interceptor.call(ok_req).is_ok());

    let mut bad_req = Request::new(());
    bad_req.metadata_mut().insert(
        "authorization",
        "Bearer wrong".parse().or_fail_with("header"),
    );
    let err = interceptor.call(bad_req).err_or_fail_with("wrong token");
    assert_eq!(err.code(), tonic::Code::Unauthenticated);

    let missing_req = Request::new(());
    let err = interceptor
        .call(missing_req)
        .err_or_fail_with("missing token");
    assert_eq!(err.code(), tonic::Code::Unauthenticated);
}

#[test]
fn auth_config_counts_bearer_or_client_ca() {
    assert!(!GrpcAuthConfig::default().has_auth());
    assert!(
        GrpcAuthConfig {
            bearer_token: Some(SecretString::from("tok")),
            client_ca_pem: None,
        }
        .has_auth()
    );
    assert!(
        GrpcAuthConfig {
            bearer_token: None,
            client_ca_pem: Some(b"---PEM---".to_vec()),
        }
        .has_auth()
    );
}
