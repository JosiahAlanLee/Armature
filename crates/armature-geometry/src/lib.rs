//! Closed parametric shells; no CSG or self-intersection repair yet.
use armature_core::{Mesh, Vec3, Material, Part, Role, Scene};
use std::f32::consts::PI;

/// Sample matching outer/inner surfaces, seal perimeter, orient positive volume.
/// u,v in [0,1]; inner flag identifies the inner sheet. No self-intersection check.
pub fn closed_grid(nu: usize, nv: usize, f: impl Fn(f32,f32,bool)->Vec3) -> Result<Mesh,String> {
    if !(1..=512).contains(&nu) || !(1..=512).contains(&nv) { return Err("grid subdivisions out of range".into()); }
    let n = (nu+1)*(nv+1);
    if n > 125_000 { return Err("grid vertex budget exceeded".into()); }
    let mut m = Mesh {positions:Vec::with_capacity(n*2),triangles:Vec::with_capacity(4*nu*nv+4*(nu+nv))};
    for inner in [false,true] {
        for j in 0..=nv { for i in 0..=nu { m.positions.push(f(i as f32/nu as f32,j as f32/nv as f32,inner)); } }
    }
    let stride = (nu+1) as u32;
    let nn=n as u32;
    for j in 0..nv { for i in 0..nu {
        let a=(j*(nu+1)+i) as u32; let b=a+1; let c=b+stride; let d=a+stride;
        m.triangles.extend([[a,b,c],[a,c,d],[a+nn,c+nn,b+nn],[a+nn,d+nn,c+nn]]);
    }}
    let mut rim:Vec<u32>=(0..=nu as u32).collect();
    rim.extend((1..=nv).map(|j|(j*(nu+1)+nu) as u32));
    rim.extend((0..nu).rev().map(|i|(nv*(nu+1)+i) as u32));
    rim.extend((1..nv).rev().map(|j|(j*(nu+1)) as u32));
    for i in 0..rim.len() {
        let a=rim[i]; let b=rim[(i+1)%rim.len()];
        m.triangles.extend([[a,a+nn,b+nn],[a,b+nn,b]]);
    }
    if m.signed_volume() < 0.0 { for t in &mut m.triangles { t.swap(1,2); } }
    if !m.positions.iter().flatten().all(|x|x.is_finite()) || !m.signed_volume().is_finite() || m.signed_volume() <= 1e-8 {
        return Err("invalid or zero-volume shell".into());
    }
    Ok(m)
}

fn surf(a:f32,z:f32,offset:f32)->Vec3 {
    let zs=[49.,53.,58.,63.,68.,72.,76.];
    let widths=[8.,9.4,11.4,12.3,13.1,12.6,9.];
    let depths=[5.3,6.2,7.1,7.7,8.2,7.5,5.3];
    let i=(0..6).find(|&i| z<=zs[i+1]).unwrap_or(5);
    let t=((z-zs[i])/(zs[i+1]-zs[i])).clamp(0.,1.);
    let w=widths[i]+t*(widths[i+1]-widths[i])+offset;
    let d=depths[i]+t*(depths[i+1]-depths[i])+offset;
    [d*a.cos(),w*a.sin(),z]
}

fn panel(a0:f32,a1:f32,nu:usize,nv:usize,offset:f32,thickness:f32,
    bottom:impl Fn(f32)->f32,top:impl Fn(f32)->f32)->Result<Mesh,String> {
    closed_grid(nu,nv,|u,v,inner|{
        let z=bottom(u)*(1.-v)+top(u)*v;
        surf(a0+(a1-a0)*u,z,offset-if inner {thickness} else {0.})
    })
}

/// First port of Cuirass 01: structural shells only, not the full ornamental master.
pub fn cuirass(master:bool)->Result<Scene,String> {
    let mut s=Scene {materials:vec![
        Material{name:"bronze".into(),base_color:[0.36,0.19,0.08,1.],metallic:0.82,roughness:0.42},
        Material{name:"ceramic".into(),base_color:[0.04,0.27,0.28,1.],metallic:0.14,roughness:0.30},
        Material{name:"cobalt".into(),base_color:[0.025,0.045,0.13,1.],metallic:0.12,roughness:0.34}
    ],parts:vec![]};
    let mut add=|name:String,mesh:Mesh,material:usize,attachment:&str| {
        s.parts.push(Part{name,mesh,material,role:Role::Surface,attachment:Some(attachment.into())});
    };
    let (n,v)=if master {(48,20)} else {(20,7)};
    for (side,sign) in [("L",1.),("R",-1.)] {
        for (region,base,mat) in [("front",0.,1),("back",PI,2)] {
            let a0=base+sign*0.065; let a1=base+sign*1.48;
            let bot=|u:f32|62.+3.5*u;
            let top=|u:f32|73.4+2.3*(PI*u).sin()-3.3*u.powi(3);
            add(format!("{region}_{side}_shell"),panel(a0,a1,n,v,0.38,1.,bot,top)?,0,"chest");
            add(format!("{region}_{side}_inlay"),panel(a0+sign*0.085,a1-sign*0.085,n,v,0.90,0.42,
                |u|bot(0.07+0.86*u)+0.92,|u|top(0.07+0.86*u)-0.95)?,mat,"chest");
        }
        for k in 0..4 {
            let a0=sign*0.055; let a1=sign*(PI-0.055);
            let center=|u:f32|52.2+k as f32*3.05+2.55*(PI*u).sin().max(0.).powf(0.9)+0.35*(2.*PI*u).sin();
            add(format!("rib_{k}_{side}"),panel(a0,a1,n,2,0.44,0.88,|u|center(u)-0.75,|u|center(u)+0.75)?,0,"chest");
        }
    }
    for (name,a) in [("front",0.),("back",PI)] {
        add(format!("{name}_keel"),panel(a-0.10,a+0.10,4,v,0.86,1.2,|u|49.4+(u-0.5).abs()*0.75,|_|74.6)?,0,"chest");
    }
    for i in 0..4 {
        let a0=i as f32*PI/2.+0.025; let a1=(i+1) as f32*PI/2.-0.025;
        let z=|u:f32|49.5+1.5*(a0+(a1-a0)*u).sin().abs();
        add(format!("waist_{i}"),panel(a0,a1,n/2,2,0.55,1.05,|u|z(u)-0.85,|u|z(u)+0.85)?,0,"spine");
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::Limits;
    #[test]
    fn shells_are_closed_and_consistent() {
        for master in [false,true] {
            let s=cuirass(master).unwrap();
            s.validate(Limits::default()).unwrap();
            assert_eq!(s.parts.len(),22);
            assert!(s.parts.iter().all(|p|p.mesh.closed_edges() && p.mesh.signed_volume()>0.));
            assert_eq!(s,cuirass(master).unwrap());
        }
    }
}
