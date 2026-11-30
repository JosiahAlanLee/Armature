//! Declarative fixture registry for `armature-geometry` and `armature-cli` (`W3-G7`).

use crate::cuirass::{cuirass, cuirass_sockets};
use crate::helmet::{helmet, helmet_sockets, helmet_with_cuirass};
use crate::socket::Socket;
use armature_core::Scene;

pub struct FixtureDescriptor {
    pub name: &'static str,
    pub summary: &'static str,
    pub build: fn(bool) -> Result<Scene, String>,
    pub sockets: fn() -> Vec<Socket>,
}

fn combined_sockets() -> Vec<Socket> {
    let mut out = cuirass_sockets();
    out.extend(helmet_sockets());
    out
}

pub const FIXTURES: &[FixtureDescriptor] = &[
    FixtureDescriptor {
        name: "cuirass",
        summary: "Structural Armored Djinn Cuirass 01 baseline (22 closed shells, no proxies)",
        build: cuirass,
        sockets: cuirass_sockets,
    },
    FixtureDescriptor {
        name: "helmet",
        summary:
            "Hollow Armored Djinn helmet + layered gorget + recessed inlays + visor ShaderProxy",
        build: helmet,
        sockets: helmet_sockets,
    },
    FixtureDescriptor {
        name: "helmet_cuirass",
        summary: "Combined world-space Cuirass 01 + Helmet + Gorget alignment assembly",
        build: helmet_with_cuirass,
        sockets: combined_sockets,
    },
];

pub fn fixture_names_csv() -> String {
    FIXTURES
        .iter()
        .map(|f| f.name)
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn lookup_fixture(name: &str) -> Result<&'static FixtureDescriptor, String> {
    FIXTURES.iter().find(|f| f.name == name).ok_or_else(|| {
        format!(
            "unknown fixture '{name}'; supported fixtures: {}",
            fixture_names_csv()
        )
    })
}
