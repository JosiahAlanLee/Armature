//! Pure-Rust RFC 6234 SHA-256 and deterministic geometry/surface fingerprinting (`W4-S1`).

use armature_core::{Role, Scene};

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            if data.len() < need {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            self.block[self.block_len..64].copy_from_slice(&data[..need]);
            let blk = self.block;
            self.compress(&blk);
            self.block_len = 0;
            data = &data[need..];
        }
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(chunk);
            self.compress(&blk);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.block[..rem.len()].copy_from_slice(rem);
            self.block_len = rem.len();
        }
    }

    #[inline]
    pub fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    #[inline]
    pub fn update_f32(&mut self, v: f32) {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        self.update_u32(bits);
    }

    pub fn update_str(&mut self, s: &str) {
        self.update_u32(s.len() as u32);
        self.update(s.as_bytes());
    }

    fn compress(&mut self, blk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (st, add) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *st = st.wrapping_add(add);
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            for b in &mut self.block[self.block_len..64] {
                *b = 0;
            }
            let blk = self.block;
            self.compress(&blk);
            self.block_len = 0;
        }
        for b in &mut self.block[self.block_len..56] {
            *b = 0;
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        self.compress(&blk);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let bytes = self.finalize();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in &bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

/// Deterministic fingerprint of all `Role::Surface` parts and materials in `scene`
/// (positions, triangle indices, part names, material indices, attachments, and material PBR values).
pub fn scene_surface_fingerprint(scene: &Scene) -> String {
    let mut h = Sha256::new();
    h.update_str("armature.surface.topology.v0.1");
    let mut used_mats = std::collections::BTreeSet::new();
    for p in scene.parts.iter().filter(|p| p.role == Role::Surface) {
        used_mats.insert(p.material);
        used_mats.extend(p.face_materials.iter().copied());
    }
    h.update_u32(used_mats.len() as u32);
    for &mi in &used_mats {
        if let Some(m) = scene.materials.get(mi) {
            h.update_str(&m.name);
            for &c in &m.base_color {
                h.update_f32(c);
            }
            h.update_f32(m.metallic);
            h.update_f32(m.roughness);
        }
    }
    let surf_count = scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .count();
    h.update_u32(surf_count as u32);
    for p in scene.parts.iter().filter(|p| p.role == Role::Surface) {
        h.update_str(&p.name);
        h.update_u32(p.material as u32);
        if !p.face_materials.is_empty() {
            h.update_str("armature.face_materials.v0.1");
            h.update_u32(p.face_materials.len() as u32);
            for &id in &p.face_materials {
                h.update_u32(id as u32);
            }
        }
        match &p.attachment {
            Some(att) => {
                h.update(&[1]);
                h.update_str(att);
            }
            None => h.update(&[0]),
        }
        h.update_u32(p.mesh.positions.len() as u32);
        for &pos in &p.mesh.positions {
            h.update_f32(pos[0]);
            h.update_f32(pos[1]);
            h.update_f32(pos[2]);
        }
        h.update_u32(p.mesh.triangles.len() as u32);
        for &tri in &p.mesh.triangles {
            h.update_u32(tri[0]);
            h.update_u32(tri[1]);
            h.update_u32(tri[2]);
        }
    }
    h.finalize_hex()
}

/// Deterministic topology-only fingerprint (part names, vertex counts, triangle index connectivity,
/// material assignments) invariant to smooth coordinate deformations but sensitive to any retessellation.
pub fn scene_connectivity_fingerprint(scene: &Scene) -> String {
    let mut h = Sha256::new();
    h.update_str("armature.surface.connectivity.v0.1");
    let surf_count = scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .count();
    h.update_u32(surf_count as u32);
    for p in scene.parts.iter().filter(|p| p.role == Role::Surface) {
        h.update_str(&p.name);
        h.update_u32(p.material as u32);
        if !p.face_materials.is_empty() {
            h.update_str("armature.face_materials.v0.1");
            h.update_u32(p.face_materials.len() as u32);
            for &id in &p.face_materials {
                h.update_u32(id as u32);
            }
        }
        h.update_u32(p.mesh.positions.len() as u32);
        h.update_u32(p.mesh.triangles.len() as u32);
        for &tri in &p.mesh.triangles {
            h.update_u32(tri[0]);
            h.update_u32(tri[1]);
            h.update_u32(tri[2]);
        }
    }
    h.finalize_hex()
}
