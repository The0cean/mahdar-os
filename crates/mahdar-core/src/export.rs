//! Word (.docx) export of Markdown outputs and transcripts.

use anyhow::Result;
use docx_rs::{
    BorderType, Docx, LineSpacing, Paragraph, Run, RunFonts, Shading, SpecialIndentType, Table,
    TableBorder, TableBorderPosition, TableBorders, TableCell, TableRow, WidthType,
};
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

const FONT: &str = "Arial";
const BODY: usize = 20; // half-points: 10 pt

fn run(text: &str, bold: bool, italic: bool, size: usize) -> Run {
    let mut r = Run::new()
        .add_text(text)
        .size(size)
        .fonts(RunFonts::new().ascii(FONT).hi_ansi(FONT).east_asia(FONT).cs(FONT));
    if bold {
        r = r.bold();
    }
    if italic {
        r = r.italic();
    }
    r
}

fn is_arabic(c: char) -> bool {
    ('\u{0600}'..='\u{06FF}').contains(&c) || ('\u{0750}'..='\u{077F}').contains(&c)
}

/// Letter counts (arabic, latin), to decide a paragraph's alignment.
fn script_counts(s: &str) -> (usize, usize) {
    s.chars().fold((0, 0), |(a, l), c| {
        if is_arabic(c) {
            (a + 1, l)
        } else if c.is_ascii_alphabetic() {
            (a, l + 1)
        } else {
            (a, l)
        }
    })
}

/// Marks a run as right-to-left. docx-rs has no setting for it, so [`pack`] turns this style
/// name into Word's `<w:rtl/>`.
const RTL: &str = "MahdarRtl";

/// Whether a paragraph reads right to left: mostly Arabic, or it starts in Arabic and has a fair
/// share of it ("موافقة على Project Diamond").
fn reads_rtl(text: &str) -> bool {
    let (arabic, latin) = script_counts(text);
    let starts = text.chars().find(|c| is_arabic(*c) || c.is_ascii_alphabetic()).is_some_and(is_arabic);
    arabic > latin || (starts && arabic * 2 >= latin)
}

/// A right-to-left paragraph's text in pieces, each with whether it is right-to-left. English
/// words and numbers stay together with what is between them ("CarPlay", "40k (Q1)", "3.5%");
/// everything else, punctuation included, goes with the Arabic.
fn pieces(text: &str) -> Vec<(bool, &str)> {
    let ltr = |c: char| c.is_alphanumeric() && !is_arabic(c);
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(ltr) {
        let arabic = rest[start..].find(is_arabic).map_or(rest.len(), |i| start + i);
        let last = rest[start..arabic].rfind(ltr).map_or(start, |i| start + i);
        let mut end = last + rest[last..].chars().next().map_or(0, char::len_utf8);
        // A bracket opened inside closes inside; "%" stays with its number.
        while let Some(c) = rest[end..arabic].chars().next() {
            let open = match c {
                ')' => '(',
                ']' => '[',
                '%' => '%',
                _ => break,
            };
            let inside = &rest[start..end];
            if c != '%' && inside.matches(open).count() <= inside.matches(c).count() {
                break;
            }
            end += c.len_utf8();
        }
        if start > 0 {
            out.push((true, &rest[..start]));
        }
        out.push((false, &rest[start..end]));
        rest = &rest[end..];
    }
    if !rest.is_empty() {
        out.push((true, rest));
    }
    out
}

/// Text with one look, before its direction is known.
struct Piece {
    text: String,
    bold: bool,
    italic: bool,
    size: usize,
    color: Option<&'static str>,
}

/// Paragraph under construction. Arabic paragraphs are written right to left.
#[derive(Default)]
struct Para {
    runs: Vec<Piece>,
    indent: Option<i32>,
}

impl Para {
    fn push(&mut self, text: &str, bold: bool, italic: bool, size: usize) {
        self.runs.push(Piece { text: text.into(), bold, italic, size, color: None });
    }
    fn build(self) -> Paragraph {
        let mut p = Paragraph::new().line_spacing(LineSpacing::new().after(80));
        let rtl = reads_rtl(&self.runs.iter().map(|r| r.text.as_str()).collect::<String>());
        if rtl {
            // No alignment: in a right-to-left paragraph the default is the right-hand side.
            p.property = p.property.bidi(true);
        }
        if let Some(ind) = self.indent {
            p = p.indent(Some(ind), Some(SpecialIndentType::Hanging(240)), None, None);
        }
        for r in &self.runs {
            for (is_rtl, text) in if rtl { pieces(&r.text) } else { vec![(false, r.text.as_str())] } {
                let mut w = run(text, r.bold, r.italic, r.size);
                if let Some(c) = r.color {
                    w = w.color(c);
                }
                p = p.add_run(if is_rtl { w.style(RTL) } else { w });
            }
        }
        p
    }
}

fn header(title: &str, subtitle: &str) -> Docx {
    let line = |text: &str, bold: bool, size: usize, color: Option<&'static str>| {
        Para { runs: vec![Piece { text: text.into(), bold, italic: false, size, color }], indent: None }.build()
    };
    Docx::new()
        .add_paragraph(line(title, true, 32, None))
        .add_paragraph(line(subtitle, false, 18, Some("666666")))
        .add_paragraph(Paragraph::new())
}

fn pack(doc: Docx) -> Result<Vec<u8>> {
    let mut buf = std::io::Cursor::new(Vec::new());
    let mut parts = doc.build();
    let xml = String::from_utf8(std::mem::take(&mut parts.document))?;
    parts.document = xml.replace(&format!("<w:rStyle w:val=\"{RTL}\" />"), "<w:rtl />").into_bytes();
    parts.pack(&mut buf)?;
    Ok(buf.into_inner())
}

/// Render Markdown (headings, paragraphs, lists, bold/italic, task lists, tables) to a .docx.
pub fn markdown_to_docx(title: &str, subtitle: &str, markdown: &str) -> Result<Vec<u8>> {
    let mut doc = header(title, subtitle);
    let parser = Parser::new_ext(markdown, Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS);

    let mut para: Option<Para> = None;
    let (mut bold, mut italic, mut size) = (false, false, BODY);
    let mut lists: Vec<Option<u64>> = Vec::new(); // per nesting level: next number, or None for bullets
    let (mut rows, mut cells): (Vec<TableRow>, Vec<TableCell>) = (Vec::new(), Vec::new());
    let (mut in_table, mut in_head) = (false, false);

    fn flush(para: &mut Option<Para>, doc: Docx) -> Docx {
        match para.take() {
            Some(p) if !p.runs.is_empty() => doc.add_paragraph(p.build()),
            _ => doc,
        }
    }

    for ev in parser {
        match ev {
            Event::Start(Tag::Heading { level, .. }) => {
                doc = flush(&mut para, doc);
                size = match level {
                    HeadingLevel::H1 => 28,
                    HeadingLevel::H2 => 24,
                    _ => 22,
                };
                bold = true;
                para = Some(Para::default());
            }
            Event::End(TagEnd::Heading(_)) => {
                doc = flush(&mut para, doc);
                size = BODY;
                bold = false;
            }
            Event::Start(Tag::Paragraph) if !in_table && lists.is_empty() => {
                doc = flush(&mut para, doc);
                para = Some(Para::default());
            }
            Event::End(TagEnd::Paragraph) if !in_table && lists.is_empty() => doc = flush(&mut para, doc),
            Event::Start(Tag::List(start)) => {
                doc = flush(&mut para, doc);
                lists.push(start);
            }
            Event::End(TagEnd::List(_)) => {
                doc = flush(&mut para, doc);
                lists.pop();
            }
            Event::Start(Tag::Item) => {
                doc = flush(&mut para, doc);
                let marker = match lists.last_mut() {
                    Some(Some(n)) => {
                        let m = format!("{n}. ");
                        *n += 1;
                        m
                    }
                    _ => "• ".to_string(),
                };
                let mut p = Para { indent: Some(360 * lists.len() as i32), ..Default::default() };
                p.push(&marker, false, false, size);
                para = Some(p);
            }
            Event::End(TagEnd::Item) => doc = flush(&mut para, doc),
            Event::TaskListMarker(done) => {
                if let Some(p) = para.as_mut() {
                    p.runs.pop(); // swap the bullet for a checkbox
                    p.push(if done { "☑ " } else { "☐ " }, false, false, size);
                }
            }
            Event::Start(Tag::Table(_)) => {
                doc = flush(&mut para, doc);
                in_table = true;
                rows.clear();
            }
            Event::End(TagEnd::Table) => {
                in_table = false;
                doc = doc.add_table(Table::new(std::mem::take(&mut rows)).set_borders(borders()));
                doc = doc.add_paragraph(Paragraph::new());
            }
            Event::Start(Tag::TableHead) => {
                in_head = true;
                cells.clear();
            }
            Event::End(TagEnd::TableHead) => {
                in_head = false;
                rows.push(TableRow::new(std::mem::take(&mut cells)));
            }
            Event::Start(Tag::TableRow) => cells.clear(),
            Event::End(TagEnd::TableRow) => rows.push(TableRow::new(std::mem::take(&mut cells))),
            Event::Start(Tag::TableCell) => para = Some(Para::default()),
            Event::End(TagEnd::TableCell) => {
                let mut cell = TableCell::new().add_paragraph(para.take().unwrap_or_default().build());
                if in_head {
                    cell = cell.shading(Shading::new().fill("F2F2F2"));
                }
                cells.push(cell);
            }
            Event::Start(Tag::Strong) => bold = true,
            Event::End(TagEnd::Strong) => bold = false,
            Event::Start(Tag::Emphasis) => italic = true,
            Event::End(TagEnd::Emphasis) => italic = false,
            Event::Text(t) | Event::Code(t) => para.get_or_insert_with(Para::default).push(&t, bold || in_head, italic, size),
            Event::SoftBreak | Event::HardBreak => para.get_or_insert_with(Para::default).push(" ", false, false, size),
            Event::Rule => doc = flush(&mut para, doc).add_paragraph(Paragraph::new()),
            _ => {}
        }
    }
    pack(flush(&mut para, doc))
}

fn borders() -> TableBorders {
    let border = |pos| TableBorder::new(pos).border_type(BorderType::Single).size(4).color("BFBFBF");
    TableBorders::new()
        .set(border(TableBorderPosition::Top))
        .set(border(TableBorderPosition::Bottom))
        .set(border(TableBorderPosition::Left))
        .set(border(TableBorderPosition::Right))
        .set(border(TableBorderPosition::InsideH))
        .set(border(TableBorderPosition::InsideV))
}

/// Transcript lines: (timestamp, speaker name or "", text), as a Time | Speaker | Text table
/// (a table keeps timestamps in place when the text is right-to-left).
pub fn transcript_to_docx(title: &str, subtitle: &str, lines: &[(String, String, String)]) -> Result<Vec<u8>> {
    let with_speakers = lines.iter().any(|(_, s, _)| !s.is_empty());
    let widths: Vec<usize> = if with_speakers { vec![1000, 1800, 6400] } else { vec![1000, 8200] };
    let cell = |text: &str, bold: bool, w: usize, shade: bool| {
        let mut p = Para::default();
        p.push(text, bold, false, if w == 1000 { 16 } else { BODY });
        let mut c = TableCell::new().add_paragraph(p.build()).width(w, WidthType::Dxa);
        if shade {
            c = c.shading(Shading::new().fill("F2F2F2"));
        }
        c
    };
    let head: &[&str] = if with_speakers { &["Time", "Speaker", "Text"] } else { &["Time", "Text"] };
    let mut rows = vec![TableRow::new(head.iter().zip(&widths).map(|(h, w)| cell(h, true, *w, true)).collect())];
    for (ts, speaker, text) in lines {
        let mut cells = vec![cell(ts, false, widths[0], false)];
        if with_speakers {
            cells.push(cell(speaker, true, widths[1], false));
        }
        cells.push(cell(text, false, *widths.last().unwrap(), false));
        rows.push(TableRow::new(cells));
    }
    pack(header(title, subtitle).add_table(Table::new(rows).set_grid(widths).set_borders(borders())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xml(docx: &[u8]) -> String {
        use std::io::Read;
        let mut z = zip::ZipArchive::new(std::io::Cursor::new(docx)).unwrap();
        let mut s = String::new();
        z.by_name("word/document.xml").unwrap().read_to_string(&mut s).unwrap();
        s
    }

    #[test]
    fn mixed_lines_split_by_direction() {
        let show = |s: &str| pieces(s).into_iter().map(|(rtl, t)| if rtl { format!("<{t}>") } else { t.to_string() }).collect::<String>();
        assert_eq!(show("اعتماد ميزانية CarPlay بقيمة 40k (Q1)."), "<اعتماد ميزانية >CarPlay< بقيمة >40k (Q1)<.>");
        assert_eq!(show("نمو 3.5% (Arab Bank) اليوم"), "<نمو >3.5% (Arab Bank)< اليوم>");
        assert_eq!(show("موافقة"), "<موافقة>");
        assert_eq!(show("Q1"), "Q1");
        for s in ["اعتماد ميزانية CarPlay بقيمة 40k (Q1).", "[12:34] سارة: OK) م", "", "é ة é"] {
            assert_eq!(pieces(s).iter().map(|p| p.1).collect::<String>(), s, "nothing is lost");
        }
    }

    #[test]
    fn direction_of_a_paragraph() {
        assert!(reads_rtl("اعتماد ميزانية CarPlay") && reads_rtl("موافقة على Project Diamond."));
        assert!(reads_rtl("CarPlay: اعتماد الميزانية الجديدة"));
        assert!(!reads_rtl("Approve the budget") && !reads_rtl("") && !reads_rtl("12:34"));
        assert!(!reads_rtl("سارة will send the revised pricing to the bank"));
    }

    #[test]
    fn arabic_paragraphs_are_right_to_left_in_word() {
        let x = xml(&markdown_to_docx("اجتماع التسعير", "Minutes", "- اعتماد ميزانية CarPlay بقيمة 40k (Q1).\n\nSend the report.").unwrap());
        // The title and the bullet, not the subtitle, the empty line or the English paragraph.
        assert_eq!(x.matches("<w:bidi />").count(), 2, "{x}");
        assert!(x.contains("<w:rtl />") && !x.contains(RTL), "{x}");
        assert!(x.contains(">40k (Q1)<") && x.contains(">CarPlay<") && x.contains(">Send the report.<"), "{x}");
        // English only: nothing changes.
        let x = xml(&transcript_to_docx("Board", "Transcript", &[("00:00".into(), "Sara".into(), "We go ahead".into())]).unwrap());
        assert!(!x.contains("bidi") && !x.contains("rtl"), "{x}");
    }
}
