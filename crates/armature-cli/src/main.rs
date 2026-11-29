use armature_core::Limits;
use std::{env,fs,process::ExitCode};
fn run()->Result<(),String>{
    let args:Vec<String>=env::args().skip(1).collect();
    if args.as_slice()==["--help"] || args.is_empty() {
        println!("armature build cuirass <output.glb> [--master]\narmature validate cuirass [--master]");
        return Ok(());
    }
    let (output,master)=match args.as_slice(){
        [cmd,fixture,path] if cmd=="build" && fixture=="cuirass"=>(Some(path),false),
        [cmd,fixture,path,flag] if cmd=="build" && fixture=="cuirass" && flag=="--master"=>(Some(path),true),
        [cmd,fixture] if cmd=="validate" && fixture=="cuirass"=>(None,false),
        [cmd,fixture,flag] if cmd=="validate" && fixture=="cuirass" && flag=="--master"=>(None,true),
        _=>return Err("invalid command; use --help".into())
    };
    let s=armature_geometry::cuirass(master)?;
    s.validate(Limits::default())?;
    for p in &s.parts {if !p.mesh.closed_edges() || p.mesh.signed_volume()<=0. {return Err(format!("not a closed oriented shell: {}",p.name));}}
    println!("{} parts; {} triangles",s.parts.len(),s.parts.iter().map(|p|p.mesh.triangles.len()).sum::<usize>());
    if let Some(path)=output {
        let data=armature_export::glb(&s,Limits::default())?;
        fs::write(path,data).map_err(|e|e.to_string())?;
    }
    Ok(())
}
fn main()->ExitCode {match run(){Ok(())=>ExitCode::SUCCESS,Err(e)=>{eprintln!("{e}");ExitCode::FAILURE}}}
