//! GLB 2.0 static exporter. Internal +X forward, Z up -> [x,z,-y].
use armature_core::{Limits,Scene,Role};

fn v3(v:[f32;3])->String {format!("[{},{},{}]",v[0],v[1],v[2])}
fn append_u32(b:&mut Vec<u8>,v:u32){b.extend(v.to_le_bytes());}

pub fn glb(scene:&Scene, limits:Limits)->Result<Vec<u8>,String>{
    scene.validate(limits)?;
    let mut bin=Vec::new();
    let (mut views,mut accessors,mut meshes,mut nodes)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
    let materials:Vec<_>=scene.materials.iter().map(|m| {
        let [r,g,b,a]=m.base_color;
        format!(r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},{a}],"metallicFactor":{},"roughnessFactor":{}}},"alphaMode":"{}"}}"#,m.name,m.metallic,m.roughness,if a<1. {"BLEND"} else {"OPAQUE"})
    }).collect();
    for p in &scene.parts {
        let idx=views.len();
        let offset=bin.len();
        let mut lo=[f32::INFINITY;3]; let mut hi=[f32::NEG_INFINITY;3];
        for &[x,y,z] in &p.mesh.positions {
            let v=[x,z,-y];
            for k in 0..3 {lo[k]=lo[k].min(v[k]); hi[k]=hi[k].max(v[k]);bin.extend(v[k].to_le_bytes());}
        }
        views.push(format!(r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{},"target":34962}}"#,bin.len()-offset));
        accessors.push(format!(r#"{{"bufferView":{idx},"componentType":5126,"count":{},"type":"VEC3","min":{},"max":{}}}"#,p.mesh.positions.len(),v3(lo),v3(hi)));
        let offset=bin.len();
        for t in &p.mesh.triangles {for &i in t {append_u32(&mut bin,i);}}
        views.push(format!(r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{},"target":34963}}"#,bin.len()-offset));
        accessors.push(format!(r#"{{"bufferView":{},"componentType":5125,"count":{},"type":"SCALAR"}}"#,idx+1,p.mesh.triangles.len()*3));
        let i=meshes.len();
        meshes.push(format!(r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{idx}}},"indices":{},"material":{}}}]}}"#,p.name,idx+1,p.material));
        let attachment=p.attachment.as_ref().map(|s|format!(r#","attachment":"{s}""#)).unwrap_or_default();
        let role=match p.role {Role::Surface=>"surface",Role::ShaderProxy=>"shader_proxy"};
        nodes.push(format!(r#"{{"name":"{}","mesh":{i},"extras":{{"role":"{role}"{attachment}}}}}"#,p.name));
    }
    let roots=(0..nodes.len()).map(|i|i.to_string()).collect::<Vec<_>>().join(",");
    let mut json=format!(r#"{{"asset":{{"version":"2.0","generator":"Armature 0.1","extras":{{"units":"map_units","axis":"X_forward_Y_up"}}}},"scene":0,"scenes":[{{"nodes":[{roots}]}}],"nodes":[{}],"meshes":[{}],"materials":[{}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,nodes.join(","),meshes.join(","),materials.join(","),accessors.join(","),views.join(","),bin.len()).into_bytes();
    while json.len()%4!=0 {json.push(b' ');}
    let total=u32::try_from(28usize+json.len()+bin.len()).map_err(|_|"GLB too large")?;
    let mut out=Vec::with_capacity(total as usize);
    out.extend(b"glTF");append_u32(&mut out,2);append_u32(&mut out,total);
    append_u32(&mut out,json.len() as u32);out.extend(b"JSON");out.extend(json);
    append_u32(&mut out,bin.len() as u32);out.extend(b"BIN\0");out.extend(bin);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::{Material,Part,Mesh};
    #[test]
    fn glb_header_and_axis() {
        let scene=Scene{materials:vec![Material{name:"m".into(),base_color:[1.;4],metallic:0.,roughness:1.}],
            parts:vec![Part{name:"p".into(),material:0,role:Role::Surface,attachment:Some("chest".into()),
            mesh:Mesh{positions:vec![[1.,2.,3.],[2.,2.,3.],[1.,3.,3.]],triangles:vec![[0,1,2]]}}]};
        let b=glb(&scene,Limits::default()).unwrap();
        let read=|i:usize|u32::from_le_bytes(b[i..i+4].try_into().unwrap()) as usize;
        assert_eq!(&b[0..4],b"glTF");assert_eq!(read(4),2);assert_eq!(read(8),b.len());
        let n=read(12);let j=std::str::from_utf8(&b[20..20+n]).unwrap();
        assert!(j.contains(r#""attachment":"chest""#));
        let pos=28+n;
        assert_eq!(f32::from_le_bytes(b[pos+4..pos+8].try_into().unwrap()),3.);
        assert_eq!(f32::from_le_bytes(b[pos+8..pos+12].try_into().unwrap()),-2.);
        assert_eq!(b,glb(&scene,Limits::default()).unwrap());
    }
}
