//! Peer authorization policy for the control socket: root, the supervisor's
//! own user, configured users, and members of configured groups.

use miax_supervisor_server::PeerCredentials;
use std::ffi::{CStr, CString};
use std::ptr;

const MAX_LOOKUP_BUFFER: usize = 1 << 20;

pub struct PeerPolicy {
    own_user_id: u32,
    allowed_users: Vec<String>,
    allowed_groups: Vec<String>,
}

impl PeerPolicy {
    pub fn new(allowed_users: Vec<String>, allowed_groups: Vec<String>) -> Self {
        Self {
            own_user_id: unsafe { libc::geteuid() },
            allowed_users,
            allowed_groups,
        }
    }

    pub fn authorize(&self, peer: PeerCredentials) -> bool {
        if peer.user_id == 0 || peer.user_id == self.own_user_id {
            return true;
        }
        if self.allowed_users.is_empty() && self.allowed_groups.is_empty() {
            return false;
        }
        let Some((name, primary_group)) = user_entry(peer.user_id) else {
            return false;
        };
        if name
            .to_str()
            .is_ok_and(|name| self.allowed_users.iter().any(|allowed| allowed == name))
        {
            return true;
        }
        if self.allowed_groups.is_empty() {
            return false;
        }

        let mut member_of = group_list(&name, primary_group);
        member_of.push(peer.group_id as libc::gid_t);
        self.allowed_groups
            .iter()
            .filter_map(|group| group_id(group))
            .any(|allowed| member_of.contains(&allowed))
    }
}

fn user_entry(user_id: u32) -> Option<(CString, libc::gid_t)> {
    let mut buffer = vec![0 as libc::c_char; 4096];
    loop {
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        let mut result: *mut libc::passwd = ptr::null_mut();
        let status = unsafe {
            libc::getpwuid_r(
                user_id as libc::uid_t,
                &mut entry,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut result,
            )
        };
        if status == libc::ERANGE && buffer.len() < MAX_LOOKUP_BUFFER {
            buffer.resize(buffer.len() * 2, 0);
            continue;
        }
        if status != 0 || result.is_null() || entry.pw_name.is_null() {
            return None;
        }
        let name = unsafe { CStr::from_ptr(entry.pw_name) }.to_owned();
        return Some((name, entry.pw_gid));
    }
}

fn group_id(name: &str) -> Option<libc::gid_t> {
    let name = CString::new(name).ok()?;
    let mut buffer = vec![0 as libc::c_char; 4096];
    loop {
        let mut entry: libc::group = unsafe { std::mem::zeroed() };
        let mut result: *mut libc::group = ptr::null_mut();
        let status = unsafe {
            libc::getgrnam_r(
                name.as_ptr(),
                &mut entry,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut result,
            )
        };
        if status == libc::ERANGE && buffer.len() < MAX_LOOKUP_BUFFER {
            buffer.resize(buffer.len() * 2, 0);
            continue;
        }
        if status != 0 || result.is_null() {
            return None;
        }
        return Some(entry.gr_gid);
    }
}

#[cfg(target_vendor = "apple")]
type GroupListEntry = libc::c_int;
#[cfg(not(target_vendor = "apple"))]
type GroupListEntry = libc::gid_t;

fn group_list(name: &CStr, primary_group: libc::gid_t) -> Vec<libc::gid_t> {
    let mut capacity: libc::c_int = 64;
    loop {
        let mut groups = vec![0 as GroupListEntry; capacity as usize];
        let mut count = capacity;
        let status = unsafe {
            libc::getgrouplist(
                name.as_ptr(),
                primary_group as _,
                groups.as_mut_ptr(),
                &mut count,
            )
        };
        if status == -1 {
            if capacity >= 65_536 {
                return vec![primary_group];
            }
            capacity = capacity.saturating_mul(4).max(count);
            continue;
        }
        groups.truncate(count.max(0) as usize);
        return groups
            .into_iter()
            .map(|group| group as libc::gid_t)
            .collect();
    }
}
