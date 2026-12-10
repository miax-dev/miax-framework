use miax_supervisor_packages::Catalog;

const VALID_FIXTURE: &str =
    include_str!("../../../docs/contracts/fixtures/package-catalog-v1.valid.json");
const INVALID_FIXTURE: &str =
    include_str!("../../../docs/contracts/fixtures/package-catalog-v1.invalid-traversal.json");

#[test]
fn shared_catalog_fixture_parses_and_round_trips() {
    let catalog = Catalog::parse(VALID_FIXTURE.as_bytes()).expect("valid catalog fixture");
    let parsed_fixture: serde_json::Value =
        serde_json::from_str(VALID_FIXTURE).expect("fixture JSON");
    let serialized = serde_json::to_value(catalog).expect("serialized catalog");

    assert_eq!(serialized, parsed_fixture);
}

#[test]
fn traversal_fixture_is_rejected() {
    assert!(Catalog::parse(INVALID_FIXTURE.as_bytes()).is_err());
}
