//! "Since last time": before or during a meeting, the earlier meetings it follows on from and
//! what is still open from them. Found from the new meeting's title: earlier meetings whose
//! titles share its words ("Weekly sync" → last week's "Weekly sync"), or that are tagged with a
//! person or organisation the title names ("Call with Sara" → meetings Sara was in).

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use serde::Serialize;

use crate::{tags, text, Brain, Todo};

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct BriefMeeting {
    pub meeting_id: String,
    pub title: String,
    /// RFC 3339
    pub created: String,
    /// Why it's here: "same title" or the entity's name.
    pub why: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Brief {
    /// Newest first.
    pub meetings: Vec<BriefMeeting>,
    /// Open to-dos from those meetings, as [`Brain::todos`] orders them.
    pub todos: Vec<Todo>,
}

/// Meetings in a brief, at most.
const MAX_MEETINGS: usize = 5;

/// Title words that say nothing about which meeting it is.
const GENERIC: &[&str] = &[
    "meeting", "meetings", "call", "calls", "recording", "session", "discussion", "update", "updates", "notes", "minutes", "teams",
    "zoom", "online", "new", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "january",
    "february", "march", "april", "june", "july", "august", "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "اجتماع", "اجتماعات", "مكالمه", "تسجيل", "جلسه", "نقاش", "حول", "بخصوص",
];

/// The words of a title that can tell meetings apart.
fn title_words(title: &str) -> HashSet<String> {
    text::search_words(title)
        .into_iter()
        .filter(|w| w.chars().count() >= 3 && !w.chars().all(|c| c.is_ascii_digit()) && !text::STOP.contains(&w.as_str()) && !GENERIC.contains(&w.as_str()))
        .collect()
}

/// Whether two titles are about the same thing: two words in common, or one telling word when
/// either title has little else.
fn same_subject(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    let shared: Vec<&String> = a.intersection(b).collect();
    shared.len() >= 2 || (shared.len() == 1 && a.len().min(b.len()) <= 2 && shared[0].chars().count() >= 4)
}

impl Brain {
    /// The brief for a meeting called `title`, leaving out the meeting `exclude` (the one being recorded).
    pub fn brief(&self, title: &str, exclude: Option<&str>) -> Result<Brief> {
        let words = title_words(title);
        let folded = format!(" {} ", text::search_words(title).join(" "));
        if words.is_empty() {
            return Ok(Brief::default());
        }
        let mut found: HashMap<String, BriefMeeting> = HashMap::new();
        {
            let c = self.conn.lock().unwrap();
            // Same subject by title.
            let mut st = c.prepare("SELECT meeting_id, title, created FROM meetings_indexed")?;
            let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
            for row in rows {
                let (id, t, created) = row?;
                if Some(id.as_str()) != exclude && same_subject(&words, &title_words(&t)) {
                    found.insert(id.clone(), BriefMeeting { meeting_id: id, title: t, created, why: "same title".into() });
                }
            }
            // People and organisations the title names, by any of their names.
            let mut st = c.prepare("SELECT key, name, aliases FROM entities WHERE type IN ('person', 'org', 'initiative')")?;
            let ents = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
            let mut named: Vec<(String, String)> = Vec::new();
            for e in ents {
                let (key, name, aliases) = e?;
                let aliases: Vec<String> = serde_json::from_str(&aliases).unwrap_or_default();
                let hit = std::iter::once(&name).chain(&aliases).any(|n| {
                    let n = text::search_words(&tags::norm(n)).join(" ");
                    n.chars().count() >= 3 && !GENERIC.contains(&n.as_str()) && folded.contains(&format!(" {n} "))
                });
                if hit {
                    named.push((key, name));
                }
            }
            let mut st = c.prepare(
                "SELECT d.meeting_id, d.title, d.created FROM mentions m JOIN meetings_indexed d ON d.meeting_id = m.meeting_id WHERE m.entity_key = ?1",
            )?;
            for (key, name) in named {
                let rows = st.query_map([&key], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
                for row in rows {
                    let (id, t, created) = row?;
                    if Some(id.as_str()) != exclude {
                        found.entry(id.clone()).or_insert(BriefMeeting { meeting_id: id, title: t, created, why: name.clone() });
                    }
                }
            }
        }
        let mut meetings: Vec<BriefMeeting> = found.into_values().collect();
        meetings.sort_by(|a, b| b.created.cmp(&a.created));
        meetings.truncate(MAX_MEETINGS);
        let ids: HashSet<&str> = meetings.iter().map(|m| m.meeting_id.as_str()).collect();
        let todos = self.todos()?.into_iter().filter(|t| t.done_at.is_none() && ids.contains(t.meeting_id.as_str())).collect();
        Ok(Brief { meetings, todos })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tags::{DocTags, TagEntity, TagItem};
    use crate::{Doc, Passage};

    fn meeting(b: &Brain, id: &str, title: &str, date: &str, people: &[&str], actions: &[&str]) {
        let doc = Doc { id: id.into(), title: title.into(), created: format!("{date}T10:00:00+03:00"), hash: "h".into() };
        b.index(&doc, &[Passage { start_s: 0.0, end_s: 30.0, speaker: None, text: "x".into() }], &[vec![1.0]]).unwrap();
        let entities = people.iter().map(|p| TagEntity { name: p.to_string(), kind: "person".into(), summary: "s".into(), ..Default::default() }).collect();
        let actions = actions.iter().map(|a| TagItem { text: a.to_string(), ..Default::default() }).collect();
        b.set_tags(id, &DocTags { entities, actions, ..Default::default() }).unwrap();
    }

    #[test]
    fn finds_earlier_meetings_by_title_or_by_who_is_named() {
        let b = Brain::open_in_memory().unwrap();
        meeting(&b, "w1", "Weekly sync with the central team", "2026-11-16", &[], &["Old item"]);
        meeting(&b, "w2", "Weekly sync - central team", "2026-11-23", &["Sara Ali"], &["Send the report", "Book the room"]);
        meeting(&b, "v", "Vendor onboarding call", "2026-11-25", &["Omar"], &["Sign the contract"]);
        meeting(&b, "x", "Budget review", "2026-11-26", &[], &["Cut travel"]);
        b.set_todo_done(b.todos().unwrap().iter().find(|t| t.text == "Book the room").unwrap().id, true).unwrap();

        // The next weekly sync: both earlier ones, newest first, and only what's still open.
        let br = b.brief("Weekly Sync (Central Team) 30 Nov", Some("now")).unwrap();
        assert_eq!(br.meetings.iter().map(|m| m.meeting_id.as_str()).collect::<Vec<_>>(), ["w2", "w1"]);
        let open: Vec<&str> = br.todos.iter().map(|t| t.text.as_str()).collect();
        assert!(open.contains(&"Send the report") && open.contains(&"Old item") && !open.contains(&"Book the room"), "{open:?}");

        // A title naming someone: the meetings they were in.
        let br = b.brief("Call with Omar", None).unwrap();
        assert_eq!((br.meetings.len(), br.meetings[0].meeting_id.as_str(), br.meetings[0].why.as_str()), (1, "v", "Omar"));
        assert_eq!(br.todos[0].text, "Sign the contract");
        assert_eq!(b.brief("1:1 with sara ali", None).unwrap().meetings[0].meeting_id, "w2");

        // One telling word is enough for a short title; generic words and dates aren't.
        assert_eq!(b.brief("Onboarding", None).unwrap().meetings[0].meeting_id, "v");
        assert!(b.brief("Meeting 01 Dec 2026", None).unwrap().meetings.is_empty());
        assert!(b.brief("Recording 01 Dec 2026 10:00", None).unwrap().meetings.is_empty());
        assert!(b.brief("", None).unwrap().meetings.is_empty());
        // The meeting itself is left out.
        assert!(b.brief("Budget review", Some("x")).unwrap().meetings.is_empty());
    }

    #[test]
    fn arabic_titles_match_with_or_without_the_article() {
        let b = Brain::open_in_memory().unwrap();
        meeting(&b, "a", "اجتماع التسعير مع البنك", "2026-11-20", &[], &["إرسال العرض"]);
        let br = b.brief("تسعير بنك", None).unwrap();
        assert_eq!(br.meetings.len(), 1);
        assert_eq!(br.todos[0].text, "إرسال العرض");
    }
}
