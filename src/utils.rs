//! Utility functions for BitNet inference

/// Format chat prompt with Llama 3 template
pub fn format_llama3_chat(system: &str, user_message: &str) -> String {
    format!(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        system, user_message
    )
}

/// Multi-turn conversation helper
pub struct ConversationHistory {
    system_prompt: String,
    messages: Vec<(String, String)>,
}

impl ConversationHistory {
    pub fn new(system_prompt: String) -> Self {
        Self {
            system_prompt,
            messages: Vec::new(),
        }
    }

    pub fn add_user_message(&mut self, message: String) {
        self.messages.push(("user".to_string(), message));
    }

    pub fn add_assistant_message(&mut self, message: String) {
        self.messages.push(("assistant".to_string(), message));
    }

    pub fn get_prompt(&self) -> String {
        let mut prompt = format!(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|>",
            self.system_prompt
        );

        for (role, content) in &self.messages {
            prompt.push_str(&format!(
                "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                role, content
            ));
        }

        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        prompt
    }

    pub fn clear(&mut self) {
        self.messages.clear();
    }

    pub fn get_message_count(&self) -> usize {
        self.messages.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_llama3_chat() {
        let system = "You are helpful.";
        let user = "Hello!";
        let result = format_llama3_chat(system, user);
        
        assert!(result.contains("<|begin_of_text|>"));
        assert!(result.contains("system"));
        assert!(result.contains("You are helpful."));
        assert!(result.contains("Hello!"));
        assert!(result.contains("<|eot_id|>"));
    }

    #[test]
    fn test_conversation_history() {
        let mut history = ConversationHistory::new("You are a bot.".to_string());
        
        history.add_user_message("Hi".to_string());
        history.add_assistant_message("Hello!".to_string());
        
        assert_eq!(history.get_message_count(), 2);
        
        let prompt = history.get_prompt();
        assert!(prompt.contains("Hi"));
        assert!(prompt.contains("Hello!"));
        
        history.clear();
        assert_eq!(history.get_message_count(), 0);
    }
}