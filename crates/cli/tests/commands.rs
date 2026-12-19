use std::process::Command;

#[test]
fn mad_engine_commands_are_discoverable() {
    for (args, expected) in [
        (&["--help"][..], "mad-engine server"),
        (&["agent", "--help"], "mad-engine agent"),
        (&["--version"], "mad-engine "),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_mad-engine"))
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success());
        assert!(String::from_utf8_lossy(&out.stdout).contains(expected));
    }
}

#[cfg(unix)]
#[test]
fn companion_requires_a_sibling_and_preserves_args_and_exit_status() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let root = std::env::temp_dir().join(format!("mad-engine-commands-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let dir = root.join("with spaces");
    fs::create_dir(&dir).unwrap();
    let cli = dir.join("mad-engine");
    fs::copy(env!("CARGO_BIN_EXE_mad-engine"), &cli).unwrap();
    let helper = root.join("mad-engine-server");
    fs::write(&helper, b"#!/bin/sh\nprintf '%s\\n' \"$@\"\nexit 19\n").unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
    let run = || {
        Command::new(&cli)
            .current_dir(&root)
            .env("PATH", &root)
            .args(["--offline", "server", "--model", "file name"])
            .output()
            .unwrap()
    };
    let missing = run();
    assert_eq!(missing.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("mad-engine-server"));
    fs::rename(helper, dir.join("mad-engine-server")).unwrap();
    let result = run();
    assert_eq!(result.status.code(), Some(19));
    assert_eq!(result.stdout, b"--offline\n--model\nfile name\n");
    fs::remove_dir_all(root).unwrap();
}
