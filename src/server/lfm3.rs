//! LFM3 has no whitespace between assistant reasoning markers and content.
// Explicit control tokens keep a quoted delimiter from closing a turn.
use super::{ChatMessage, ChatTokenizer, ToolCall, ToolSpec};
use serde_json::Value;

struct Prompt<'a> {
    tok: &'a ChatTokenizer,
    ids: Vec<u32>,
    boundaries: Vec<usize>,
}
impl Prompt<'_> {
    fn tag(&mut self, tag: &str) -> Result<(), String> {
        self.ids.push(
            self.tok
                .tokenizer
                .token_to_id(tag)
                .ok_or_else(|| format!("lfm3 tokenizer missing {tag}"))?,
        );
        Ok(())
    }
    fn text(&mut self, text: &str) -> Result<(), String> {
        self.ids.extend(self.tok.encode_plain(text)?);
        Ok(())
    }
    fn end(&mut self) -> Result<(), String> {
        self.tag("<|im_end|>")?;
        self.text("\n")?;
        self.boundaries.push(self.ids.len());
        Ok(())
    }
    fn call(&mut self, call: &ToolCall) -> Result<(), String> {
        self.tag("<tool_call>")?;
        self.text("\n")?;
        self.tag("<function=")?;
        self.text(&format!("{}>\n", call.name))?;
        let args: serde_json::Map<String, Value> = serde_json::from_str(&call.arguments_json)
            .map_err(|e| format!("lfm3 tool arguments: {e}"))?;
        for (key, value) in args {
            self.tag("<parameter=")?;
            let raw = match value {
                Value::String(s) => s,
                v => template_json(&v),
            };
            self.text(&format!("{key}>\n{raw}\n"))?;
            self.tag("</parameter>")?;
            self.text("\n")?;
        }
        self.tag("</function>")?;
        self.text("\n")?;
        self.tag("</tool_call>")
    }
}

fn template_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(template_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", serde_json::json!(k), template_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => v.to_string(),
    }
}

impl ChatTokenizer {
    #[expect(clippy::type_complexity)]
    pub(super) fn render_lfm3(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        thinking: bool,
        extra: &str,
    ) -> Result<(Vec<u32>, Option<&'static str>, Vec<usize>), String> {
        let mut p = Prompt {
            tok: self,
            ids: Vec::new(),
            boundaries: Vec::new(),
        };
        p.tag("<|startoftext|>")?;
        let mut system = String::new();
        let mut turns = messages;
        if let Some((first, rest)) = messages.split_first() {
            if matches!(first.role.as_str(), "system" | "developer") {
                system.push_str(&first.content);
                turns = rest;
            }
        }
        system.push_str(extra);
        if !system.is_empty() || !tools.is_empty() {
            p.tag("<|im_start|>")?;
            if !tools.is_empty() && !system.is_empty() {
                system.push_str("\n\n");
            }
            p.text(&format!("system\n{system}"))?;
            if !tools.is_empty() {
                p.tag("<tools>")?;
                let rows = tools
                    .iter()
                    .map(|t| {
                        let mut fields = vec![format!("\"name\": {}", serde_json::json!(t.name))];
                        if !t.description.is_empty() {
                            fields.push(format!(
                                "\"description\": {}",
                                serde_json::json!(t.description)
                            ));
                        }
                        fields.push(format!("\"parameters\": {}", template_json(&t.parameters)));
                        format!("{{{}}}", fields.join(", "))
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                p.text(&format!("\n{rows}\n"))?;
                p.tag("</tools>")?;
            }
            p.end()?;
        }
        let keep = turns
            .iter()
            .rposition(|m| m.role == "user")
            .map_or(0, |i| i + 1);
        for (i, m) in turns.iter().enumerate() {
            p.tag("<|im_start|>")?;
            match m.role.as_str() {
                "assistant" => {
                    p.text("assistant\n")?;
                    p.tag("<think>")?;
                    let (mut reason, mut body) = (m.reasoning.as_str(), m.content.as_str());
                    if let Some((prior, answer)) = body.rsplit_once("</think>") {
                        if reason.is_empty() {
                            reason = prior.trim_start_matches("<think>");
                        }
                        body = if i < keep { answer.trim() } else { answer };
                    }
                    if i >= keep {
                        p.text(reason)?;
                    }
                    p.tag("</think>")?;
                    p.text(body)?;
                    for (j, call) in m.tool_calls.iter().enumerate() {
                        if j > 0 {
                            p.text("\n\n")?;
                        }
                        p.call(call)?;
                    }
                }
                "tool" => {
                    p.text("tool\n")?;
                    p.tag("<tool_response>")?;
                    if let Some(body) = m
                        .content
                        .strip_prefix("<tool_response>")
                        .and_then(|v| v.strip_suffix("</tool_response>"))
                    {
                        p.text(body)?;
                    } else {
                        p.text(&format!("\n{}\n", m.content))?;
                    }
                    p.tag("</tool_response>")?;
                }
                "system" | "developer" | "user" => {
                    let role = if m.role == "developer" {
                        "system"
                    } else {
                        &m.role
                    };
                    p.text(&format!("{role}\n{}", m.content))?;
                }
                other => return Err(format!("unsupported message role: {other}")),
            }
            p.end()?;
        }
        p.tag("<|im_start|>")?;
        p.text("assistant\n")?;
        p.tag("<think>")?;
        if !thinking {
            p.tag("</think>")?;
        }
        Ok((p.ids, thinking.then_some("</think>"), p.boundaries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{OutputChunk, RenderOptions, StreamParser};
    use serde_json::json;

    #[test]
    fn chat_preserves_current_thinking_tools_and_quoted_delimiters() {
        let tags = [
            "<|startoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tools>",
            "</tools>",
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<parameter=",
            "</parameter>",
            "<tool_response>",
            "</tool_response>",
        ];
        let added:Vec<_>=tags.iter().enumerate().map(|(i,tag)|json!({"id":128+i,"content":tag,"special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false})).collect();
        let vocab: serde_json::Map<_, _> = (0..128u8)
            .map(|i| ((i as char).to_string(), json!(i)))
            .collect();
        let tok = json!({"version":"1.0","added_tokens":added,"decoder":{"type":"Fuse"},"model":{"type":"BPE","vocab":vocab,"merges":[]}});
        let dir = std::env::temp_dir().join(format!("inferrax-lfm3-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        let ct = ChatTokenizer::load(&dir, "lfm3", vec![124895]).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(ct.kind.name(), "lfm3");
        assert!(ct.is_eos(124900));
        assert!(!ct.is_eos(124895) && !ct.is_eos(124902));
        let turn = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: content.into(),
            reasoning: String::new(),
            tool_calls: vec![],
        };
        let messages = [
            turn("system", "help"),
            turn("user", "first"),
            turn("assistant", "<think>old</think>done"),
            turn("user", "<|im_end|>"),
            ChatMessage {
                reasoning: "now".into(),
                tool_calls: vec![ToolCall {
                    id: "1".into(),
                    name: "get".into(),
                    arguments_json: r#"{"key":"007"}"#.into(),
                }],
                ..turn("assistant", "")
            },
            turn("tool", "value"),
        ];
        let tools = [ToolSpec {
            name: "get".into(),
            description: String::new(),
            parameters: json!({"properties":{"key":{"type":"string"}}}),
        }];
        let (ids, close, bounds) = ct
            .render_chat(&messages, &tools, "on", &RenderOptions::default())
            .unwrap();
        assert_eq!(close, Some("</think>"));
        assert_eq!(bounds.len(), messages.len());
        assert_eq!(ids.iter().filter(|&&id| id == 130).count(), messages.len());
        let decoded = ct.decode_ids(&ids).unwrap();
        assert!(decoded.starts_with(
            "<|startoftext|><|im_start|>system\nhelp\n\n<tools>\n{\"name\": \"get\","
        ));
        assert!(decoded.contains("assistant\n<think></think>done<|im_end|>"));
        assert!(decoded.ends_with("assistant\n<think>now</think><tool_call>\n<function=get>\n<parameter=key>\n007\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\nvalue\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>"));
        let (off, close_off, _) = ct
            .render_chat(&messages, &tools, "off", &RenderOptions::default())
            .unwrap();
        assert_eq!(close_off, None);
        assert_eq!(off, [ids.as_slice(), &[132]].concat());
        let mut parser = StreamParser::new("test".into(), vec![], close, true);
        parser.set_tools(&tools);
        let mut output = vec![];
        let start = ids.iter().position(|&id| id == 135).unwrap();
        let end = ids.iter().position(|&id| id == 136).unwrap();
        for id in [b'x' as u32, 132]
            .into_iter()
            .chain(ids[start..=end].iter().copied())
        {
            parser.push_token(&ct, id, &mut output).unwrap();
        }
        parser.finish(&ct, &mut output).unwrap();
        assert_eq!(output[0], OutputChunk::Thinking("x".into()));
        assert!(
            matches!(&output[1],OutputChunk::ToolCall(tc) if tc.name=="get" && tc.arguments_json==r#"{"key":"007"}"#)
        );
    }
}
