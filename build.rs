fn main() -> Result<(), Box<dyn std::error::Error>> {
    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    let mut config = prost_build::Config::new();
    config.protoc_executable(protoc);

    if std::env::var("CARGO_FEATURE_GRPC").is_ok() {
        // When the `grpc` feature is enabled, tonic_build generates both the prost message
        // types AND the service trait + server/client stubs in one pass.
        tonic_prost_build::configure()
            .build_server(true)
            .build_client(true)
            .compile_with_config(config, &["proto/superglue.proto"], &["proto/"])?;
    } else {
        config.compile_protos(&["proto/superglue.proto"], &["proto/"])?;
    }
    Ok(())
}
