//! Dependency resolution and update checks producing an executable plan.

use crate::catalog::{Artifact, Catalog, Dependency, PackageKind, PackageVersion, Selection};
use crate::error::{PackageError, Result};
use crate::inventory::Inventory;
use crate::util::sha256_hex;
use semver::{Version, VersionReq};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub struct ResolveRequest {
    pub channel: String,
    /// Packages to install or keep, optionally constrained.
    pub requested: Vec<(String, Option<VersionReq>)>,
    /// Also select packages marked `essential`. `mandatory` ones are always
    /// selected.
    pub include_essential: bool,
    /// Prefer the newest acceptable version even when the installed version
    /// still satisfies every constraint.
    pub upgrade: bool,
    /// Reinstall these packages even when the chosen version is installed,
    /// e.g. to repair a damaged component.
    pub reinstall: Vec<String>,
    pub supervisor_version: Version,
    pub target: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PlanAction {
    Install,
    Update { from: Version },
    Downgrade { from: Version },
    Reinstall,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanStep {
    pub id: String,
    pub name: String,
    pub kind: PackageKind,
    pub selection: Selection,
    #[serde(flatten)]
    pub action: PlanAction,
    pub version: Version,
    pub artifact: Artifact,
}

/// Ordered changes; dependencies come before their dependents.
#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub channel: String,
    pub catalog_sequence: u64,
    /// Digest of the parsed catalog used for this plan, including its metadata.
    pub catalog_sha256: String,
    pub steps: Vec<PlanStep>,
    /// Selected packages whose installed version is kept.
    pub unchanged: Vec<String>,
    pub download_bytes: u64,
}

impl Plan {
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

#[derive(Clone)]
struct Choice<'a> {
    version: Version,
    dependencies: Vec<Dependency>,
    entry: Option<&'a PackageVersion>,
}

impl PartialEq for Choice<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.version == other.version
    }
}

const MAX_ITERATIONS: usize = 64;

/// Resolve the requested set (plus mandatory packages) against `catalog`.
pub fn resolve(catalog: &Catalog, inventory: &Inventory, request: &ResolveRequest) -> Result<Plan> {
    if !catalog.channels.contains_key(&request.channel) {
        return Err(PackageError::Resolution(format!(
            "unknown channel {:?}",
            request.channel
        )));
    }
    let mut roots: BTreeMap<String, Vec<(String, VersionReq)>> = BTreeMap::new();
    for (id, requirement) in &request.requested {
        if catalog.package(id).is_none() && inventory.get(id).is_none() {
            return Err(PackageError::UnknownPackage(id.clone()));
        }
        roots
            .entry(id.clone())
            .or_default()
            .extend(requirement.clone().map(|req| ("request".to_owned(), req)));
    }
    for package in &catalog.packages {
        let selected = match package.selection {
            Selection::Mandatory => true,
            Selection::Essential => request.include_essential,
            Selection::Optional => false,
        };
        if selected {
            roots.entry(package.id.clone()).or_default();
        }
    }

    let mut chosen: BTreeMap<String, Choice> = BTreeMap::new();
    let mut converged = false;
    for _ in 0..MAX_ITERATIONS {
        let mut constraints = roots.clone();
        for (id, choice) in &chosen {
            for dependency in &choice.dependencies {
                constraints
                    .entry(dependency.id.clone())
                    .or_default()
                    .push((id.clone(), dependency.version.clone()));
            }
        }
        // Installed packages outside the selection still constrain it.
        for installed in inventory.packages.values() {
            if constraints.contains_key(&installed.id) || chosen.contains_key(&installed.id) {
                continue;
            }
            for dependency in &installed.dependencies {
                if let Some(list) = constraints.get_mut(&dependency.id) {
                    list.push((installed.id.clone(), dependency.version.clone()));
                }
            }
        }
        let mut next = BTreeMap::new();
        for (id, requirements) in &constraints {
            next.insert(
                id.clone(),
                choose(catalog, inventory, request, id, requirements)?,
            );
        }
        if next == chosen {
            converged = true;
            break;
        }
        chosen = next;
    }
    if !converged {
        return Err(PackageError::Resolution(
            "dependency constraints did not converge".into(),
        ));
    }

    let mut steps = Vec::new();
    let mut unchanged = Vec::new();
    let mut visited = BTreeSet::new();
    for id in chosen.keys() {
        order(id, &chosen, &mut visited, &mut |id| {
            let choice = &chosen[id];
            let installed = inventory.get(id);
            let action = match installed {
                None => Some(PlanAction::Install),
                Some(installed)
                    if choice.version.build.as_str().starts_with("local.")
                        && installed.version != choice.version
                        && installed.version.cmp_precedence(&choice.version).is_eq() =>
                {
                    Some(PlanAction::Update {
                        from: installed.version.clone(),
                    })
                }
                Some(installed) if installed.version < choice.version => Some(PlanAction::Update {
                    from: installed.version.clone(),
                }),
                Some(installed) if installed.version > choice.version => {
                    Some(PlanAction::Downgrade {
                        from: installed.version.clone(),
                    })
                }
                Some(_) if request.reinstall.iter().any(|name| name == id) => {
                    Some(PlanAction::Reinstall)
                }
                Some(_) => None,
            };
            match (action, choice.entry) {
                (Some(action), Some(entry)) => {
                    let package = catalog
                        .package(id)
                        .expect("chosen entries come from the catalog");
                    steps.push(PlanStep {
                        id: id.to_owned(),
                        name: package.name.clone(),
                        kind: package.kind,
                        selection: package.selection,
                        action,
                        version: entry.version.clone(),
                        artifact: entry.artifacts[&request.target].clone(),
                    });
                }
                _ => unchanged.push(id.to_owned()),
            }
        });
    }
    let download_bytes = steps.iter().map(|step| step.artifact.size).sum();
    Ok(Plan {
        channel: request.channel.clone(),
        catalog_sequence: catalog.sequence,
        catalog_sha256: catalog_sha256(catalog)?,
        steps,
        unchanged,
        download_bytes,
    })
}

pub(crate) fn catalog_sha256(catalog: &Catalog) -> Result<String> {
    let bytes = serde_json::to_vec(catalog)
        .map_err(|error| PackageError::json("catalog fingerprint", error))?;
    Ok(sha256_hex(&bytes))
}

/// Plan updates for every installed package plus missing mandatory ones.
pub fn check_updates(
    catalog: &Catalog,
    inventory: &Inventory,
    channel: &str,
    supervisor_version: &Version,
    target: &str,
) -> Result<Plan> {
    let request = ResolveRequest {
        channel: channel.to_owned(),
        requested: inventory
            .packages
            .keys()
            .map(|id| (id.clone(), None))
            .collect(),
        include_essential: false,
        upgrade: true,
        reinstall: Vec::new(),
        supervisor_version: supervisor_version.clone(),
        target: target.to_owned(),
    };
    resolve(catalog, inventory, &request)
}

fn choose<'a>(
    catalog: &'a Catalog,
    inventory: &Inventory,
    request: &ResolveRequest,
    id: &str,
    requirements: &[(String, VersionReq)],
) -> Result<Choice<'a>> {
    let satisfies = |version: &Version| requirements.iter().all(|(_, req)| req.matches(version));
    let package = catalog.package(id);
    let installed = inventory.get(id);
    let usable = |entry: &&PackageVersion| {
        satisfies(&entry.version)
            && entry.supports_supervisor(&request.supervisor_version)
            && entry.artifacts.contains_key(&request.target)
    };
    if let Some(installed) = installed
        && (!request.upgrade || package.is_none())
        && satisfies(&installed.version)
        && !request.reinstall.iter().any(|name| name == id)
    {
        return Ok(Choice {
            version: installed.version.clone(),
            dependencies: installed.dependencies.clone(),
            entry: package.and_then(|package| package.version(&installed.version)),
        });
    }
    let package = package.ok_or_else(|| PackageError::UnknownPackage(id.to_owned()))?;
    if let Some(installed) = installed
        && request.reinstall.iter().any(|name| name == id)
        && !request.upgrade
        && let Some(entry) = package.version(&installed.version).filter(usable)
    {
        return Ok(Choice {
            version: entry.version.clone(),
            dependencies: entry.dependencies.clone(),
            entry: Some(entry),
        });
    }
    let entry = package
        .versions_in_channel(&request.channel)
        .find(usable)
        .ok_or_else(|| {
            let wanted = requirements
                .iter()
                .map(|(by, req)| format!("{req} (required by {by})"))
                .collect::<Vec<_>>()
                .join(", ");
            PackageError::Resolution(format!(
                "no version of {id} on channel {} for {} satisfies {}",
                request.channel,
                request.target,
                if wanted.is_empty() {
                    "*".to_owned()
                } else {
                    wanted
                }
            ))
        })?;
    Ok(Choice {
        version: entry.version.clone(),
        dependencies: entry.dependencies.clone(),
        entry: Some(entry),
    })
}

fn order(
    id: &str,
    chosen: &BTreeMap<String, Choice>,
    visited: &mut BTreeSet<String>,
    emit: &mut dyn FnMut(&str),
) {
    if !visited.insert(id.to_owned()) {
        return;
    }
    if let Some(choice) = chosen.get(id) {
        for dependency in &choice.dependencies {
            order(&dependency.id, chosen, visited, emit);
        }
    }
    emit(id);
}
