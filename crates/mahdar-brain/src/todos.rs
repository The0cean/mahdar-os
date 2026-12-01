//! The to-do list: the action items of tagged meetings, plus ones added by hand.
//!
//! A meeting's to-dos follow its tags: tagging it again adds new action items and drops the ones
//! it no longer has. What the user did to one (ticked it off, edited or removed it) is kept,
//! because rows are matched by their text, not replaced.

use std::collections::HashSet;

use anyhow::{ensure, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;

use crate::tags::TagItem;
use crate::Brain;

pub(crate) const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS todos (
  id INTEGER PRIMARY KEY, meeting_id TEXT NOT NULL DEFAULT '', item_key TEXT NOT NULL DEFAULT '',
  text TEXT NOT NULL, owner TEXT NOT NULL DEFAULT '', due TEXT NOT NULL DEFAULT '', due_date TEXT NOT NULL DEFAULT '',
  ts REAL, done_at TEXT, edited INTEGER NOT NULL DEFAULT 0, removed INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS todos_meeting ON todos(meeting_id);
"#;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Todo {
    pub id: i64,
    /// The meeting it comes from; "" when added by hand.
    pub meeting_id: String,
    /// That meeting's title and date (RFC 3339); "" when added by hand.
    pub title: String,
    pub meeting_date: String,
    pub text: String,
    pub owner: String,
    /// As said in the meeting, e.g. "next Thursday".
    pub due: String,
    /// "YYYY-MM-DD" when known.
    pub due_date: String,
    /// Where in the recording it was said, in seconds.
    pub ts: Option<f64>,
    /// When it was ticked off (RFC 3339).
    pub done_at: Option<String>,
    pub created: String,
}

/// Comparable form of an item's text: folded, lowercased, punctuation and spacing ignored.
pub fn item_key(text: &str) -> String {
    crate::text::fold(text).split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// A due date as "YYYY-MM-DD", or "" when `s` isn't one.
pub fn clean_date(s: &str) -> String {
    chrono::NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d").map(|d| d.format("%Y-%m-%d").to_string()).unwrap_or_default()
}

/// Bring a meeting's to-dos in line with its action items (inside [`Brain::set_tags`]).
pub(crate) fn sync(c: &Connection, meeting_id: &str, actions: &[TagItem], now: &str) -> Result<()> {
    let mut seen = HashSet::new();
    for it in actions.iter().filter(|i| !i.text.trim().is_empty()) {
        let key = item_key(&it.text);
        if !seen.insert(key.clone()) {
            continue;
        }
        let ts = crate::text::parse_ts(&it.timestamp);
        let row: Option<(i64, bool)> = c
            .query_row("SELECT id, edited FROM todos WHERE meeting_id = ?1 AND item_key = ?2", params![meeting_id, key], |r| {
                Ok((r.get(0)?, r.get::<_, i64>(1)? != 0))
            })
            .optional()?;
        match row {
            // Edited by hand: the user's wording, owner and date stay.
            Some((_, true)) => {}
            Some((id, false)) => {
                c.execute(
                    "UPDATE todos SET text = ?2, owner = ?3, due = ?4, due_date = ?5, ts = ?6 WHERE id = ?1",
                    params![id, it.text.trim(), it.owner.trim(), it.due.trim(), clean_date(&it.due_date), ts],
                )?;
            }
            None => {
                c.execute(
                    "INSERT INTO todos (meeting_id, item_key, text, owner, due, due_date, ts, created) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![meeting_id, key, it.text.trim(), it.owner.trim(), it.due.trim(), clean_date(&it.due_date), ts, now],
                )?;
            }
        }
    }
    // Items the meeting no longer has go, unless the user did something with them.
    let gone: Vec<i64> = {
        let mut st = c.prepare("SELECT id, item_key FROM todos WHERE meeting_id = ?1 AND done_at IS NULL AND edited = 0 AND removed = 0")?;
        let rows = st.query_map([meeting_id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().filter(|(_, k)| !seen.contains(k)).map(|(id, _)| id).collect()
    };
    for id in gone {
        c.execute("DELETE FROM todos WHERE id = ?1", [id])?;
    }
    Ok(())
}

/// Meetings tagged before the to-do list existed: their action items become to-dos, once.
pub(crate) fn backfill(c: &Connection, now: &str) -> Result<()> {
    let rows: Vec<(String, String, String, String, Option<f64>)> = {
        let mut st = c.prepare(
            "SELECT meeting_id, text, owner, due, ts FROM items WHERE kind = 'action'
             AND meeting_id NOT IN (SELECT DISTINCT meeting_id FROM todos) ORDER BY rowid",
        )?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    for (mid, text, owner, due, ts) in rows {
        c.execute(
            "INSERT INTO todos (meeting_id, item_key, text, owner, due, ts, created) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![mid, item_key(&text), text, owner, due, ts, now],
        )?;
    }
    Ok(())
}

/// Removing a meeting removes its to-dos.
pub(crate) fn remove_meeting(c: &Connection, meeting_id: &str) -> Result<()> {
    c.execute("DELETE FROM todos WHERE meeting_id = ?1", [meeting_id])?;
    Ok(())
}

const COLS: &str = "t.id, t.meeting_id, COALESCE(d.title, ''), COALESCE(d.created, ''), t.text, t.owner, t.due, t.due_date, t.ts, t.done_at, t.created";

fn todo_row(r: &rusqlite::Row) -> rusqlite::Result<Todo> {
    Ok(Todo {
        id: r.get(0)?,
        meeting_id: r.get(1)?,
        title: r.get(2)?,
        meeting_date: r.get(3)?,
        text: r.get(4)?,
        owner: r.get(5)?,
        due: r.get(6)?,
        due_date: r.get(7)?,
        ts: r.get(8)?,
        done_at: r.get(9)?,
        created: r.get(10)?,
    })
}

impl Brain {
    /// Every to-do: open ones first, by due date (undated last), then newest meeting first.
    pub fn todos(&self) -> Result<Vec<Todo>> {
        let c = self.conn.lock().unwrap();
        let mut st = c.prepare(&format!(
            "SELECT {COLS} FROM todos t LEFT JOIN meetings_indexed d ON d.meeting_id = t.meeting_id WHERE t.removed = 0
             ORDER BY t.done_at IS NOT NULL, t.due_date = '', t.due_date, COALESCE(d.created, t.created) DESC, t.ts, t.id"
        ))?;
        let rows = st.query_map([], todo_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn todo(c: &Connection, id: i64) -> Result<Todo> {
        c.query_row(&format!("SELECT {COLS} FROM todos t LEFT JOIN meetings_indexed d ON d.meeting_id = t.meeting_id WHERE t.id = ?1"), [id], todo_row)
            .optional()?
            .ok_or_else(|| anyhow::anyhow!("that to-do is gone"))
    }

    /// Add a to-do by hand. `due_date`: "YYYY-MM-DD" or "".
    pub fn add_todo(&self, text: &str, owner: &str, due_date: &str) -> Result<Todo> {
        let text = text.trim();
        ensure!(!text.is_empty(), "type what needs doing");
        let c = self.conn.lock().unwrap();
        c.execute(
            "INSERT INTO todos (meeting_id, item_key, text, owner, due_date, edited, created) VALUES ('', ?1, ?2, ?3, ?4, 1, ?5)",
            params![item_key(text), text, owner.trim(), clean_date(due_date), crate::now()],
        )?;
        Self::todo(&c, c.last_insert_rowid())
    }

    /// Change a to-do's text, owner or due date. Tagging its meeting again won't change it back.
    pub fn edit_todo(&self, id: i64, text: &str, owner: &str, due_date: &str) -> Result<Todo> {
        let text = text.trim();
        ensure!(!text.is_empty(), "a to-do needs some text");
        let c = self.conn.lock().unwrap();
        let old = Self::todo(&c, id)?;
        let due_date = clean_date(due_date);
        // What was said ("next Thursday") no longer applies once the date is changed.
        let due = if due_date == old.due_date { old.due } else { String::new() };
        c.execute(
            "UPDATE todos SET text = ?2, owner = ?3, due = ?4, due_date = ?5, edited = 1 WHERE id = ?1",
            params![id, text, owner.trim(), due, due_date],
        )?;
        Self::todo(&c, id)
    }

    pub fn set_todo_done(&self, id: i64, done: bool) -> Result<Todo> {
        let c = self.conn.lock().unwrap();
        let at = done.then(crate::now);
        c.execute("UPDATE todos SET done_at = ?2 WHERE id = ?1", params![id, at])?;
        Self::todo(&c, id)
    }

    /// Take a to-do off the list. One from a meeting is remembered as removed, so tagging the
    /// meeting again doesn't bring it back.
    pub fn remove_todo(&self, id: i64) -> Result<()> {
        let c = self.conn.lock().unwrap();
        c.execute("DELETE FROM todos WHERE id = ?1 AND meeting_id = ''", [id])?;
        c.execute("UPDATE todos SET removed = 1 WHERE id = ?1", [id])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tags::{DocTags, TagItem};
    use crate::{Doc, Passage};

    fn act(text: &str, owner: &str, due_date: &str) -> TagItem {
        TagItem { text: text.into(), owner: owner.into(), due: "Thursday".into(), due_date: due_date.into(), timestamp: "01:30".into(), ..Default::default() }
    }

    fn tag(b: &Brain, id: &str, actions: Vec<TagItem>) {
        b.set_tags(id, &DocTags { actions, ..Default::default() }).unwrap();
    }

    #[test]
    fn todos_follow_the_tags_but_keep_what_the_user_did() {
        let b = Brain::open_in_memory().unwrap();
        let doc = Doc { id: "m1".into(), title: "Weekly".into(), created: "2026-11-01T10:00:00+03:00".into(), hash: "h".into() };
        b.index(&doc, &[Passage { start_s: 0.0, end_s: 30.0, speaker: None, text: "x".into() }], &[vec![1.0]]).unwrap();
        tag(&b, "m1", vec![act("Send the report", "Sara", "2026-11-05"), act("Book the room", "", "not a date"), act("Call the bank", "Omar", "")]);
        let t = b.todos().unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!((t[0].text.as_str(), t[0].due_date.as_str(), t[0].title.as_str(), t[0].ts), ("Send the report", "2026-11-05", "Weekly", Some(90.0)));
        assert!(t.iter().all(|x| x.due_date.is_empty() || x.due_date == "2026-11-05"), "a bad date is dropped");
        let report = t[0].id;
        let room = t.iter().find(|x| x.text == "Book the room").unwrap().id;
        let bank = t.iter().find(|x| x.text == "Call the bank").unwrap().id;

        // The user ticks one off, edits one, removes one, adds one.
        b.set_todo_done(report, true).unwrap();
        b.edit_todo(room, "Book the big room", "Me", "2026-11-03").unwrap();
        b.remove_todo(bank).unwrap();
        let mine = b.add_todo("Read the contract", "", "").unwrap();
        assert_eq!(mine.meeting_id, "");

        // Tagged again: the same items in other words and punctuation, one new, one gone.
        tag(&b, "m1", vec![act("Send the report.", "Sara", "2026-11-05"), act("book the ROOM", "", ""), act("Call the bank", "Omar", ""), act("Draft the memo", "", "")]);
        let t = b.todos().unwrap();
        let texts: Vec<&str> = t.iter().map(|x| x.text.as_str()).collect();
        // Open ones by due date, then undated ones newest first (the hand-made one is from today); done last.
        assert_eq!(texts, ["Book the big room", "Read the contract", "Draft the memo", "Send the report."]);
        assert!(t.last().unwrap().done_at.is_some(), "still done");
        assert_eq!(t[0].owner, "Me");
        assert!(t[0].due.is_empty(), "the stated due went with the new date");

        // An item the meeting no longer has goes; a done one stays.
        tag(&b, "m1", vec![act("Send the report", "", "")]);
        let texts: Vec<String> = b.todos().unwrap().into_iter().map(|x| x.text).collect();
        assert_eq!(texts, ["Book the big room", "Read the contract", "Send the report"]);

        // Removing a meeting removes its to-dos; the hand-made one stays.
        b.remove("m1").unwrap();
        let left: Vec<String> = b.todos().unwrap().into_iter().map(|x| x.text).collect();
        assert_eq!(left, ["Read the contract"]);
        b.remove_todo(mine.id).unwrap();
        assert!(b.todos().unwrap().is_empty());
        assert!(b.add_todo("  ", "", "").is_err());
    }

    #[test]
    fn meetings_tagged_before_the_list_existed_bring_their_actions_once() {
        let b = Brain::open_in_memory().unwrap();
        {
            let c = b.conn.lock().unwrap();
            c.execute("INSERT INTO items (meeting_id, kind, text, owner, due, ts) VALUES ('old', 'action', 'Send it', 'Sara', 'Friday', 12.0)", []).unwrap();
            c.execute("INSERT INTO items (meeting_id, kind, text) VALUES ('old', 'decision', 'Go ahead')", []).unwrap();
            crate::migrate(&c).unwrap();
            crate::migrate(&c).unwrap();
        }
        let t = b.todos().unwrap();
        assert_eq!(t.len(), 1, "once, and only actions");
        assert_eq!((t[0].text.as_str(), t[0].owner.as_str(), t[0].due.as_str(), t[0].ts), ("Send it", "Sara", "Friday", Some(12.0)));
    }

    #[test]
    fn keys_ignore_case_spacing_and_arabic_variants() {
        assert_eq!(item_key("  Send the REPORT. "), "send the report");
        assert_eq!(item_key("إرسال التقرير"), item_key("ارسال  التقرير!"));
        assert_eq!(clean_date("2026-02-30"), "");
        assert_eq!(clean_date(" 2026-12-01 "), "2026-12-01");
    }
}
