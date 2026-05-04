import React, { useState, useEffect } from 'react';
import { Box, Text, Newline, useInput, useApp } from 'ink';
import TextInput from 'ink-text-input';
import SelectInput from 'ink-select-input';
import Spinner from 'ink-spinner';
import axios from 'axios';

interface Message {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

interface Session {
  session_id: string;
  message_count: number;
  first_message: string;
  last_message: string;
}

const App: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [showSessionList, setShowSessionList] = useState(false);
  const [selectedModel, setSelectedModel] = useState('claude-opus-4.6');
  const [selectedProvider, setSelectedProvider] = useState('anthropic');
  const [models, setModels] = useState<{ name: string; provider: string }[]>([]);
  const { exit } = useApp();

  // Load sessions on start
  useEffect(() => {
    loadSessions();
    loadModels();
  }, []);

  const loadSessions = async () => {
    try {
      const response = await axios.get('http://localhost:8000/api/chat/sessions');
      setSessions(response.data.sessions);
    } catch (error) {
      console.error('Failed to load sessions:', error);
    }
  };

  const loadModels = async () => {
    try {
      const response = await axios.get('http://localhost:8000/api/models');
      setModels(response.data.models);
    } catch (error) {
      console.error('Failed to load models:', error);
    }
  };

  const handleSendMessage = async () => {
    if (!input.trim()) return;

    const userMessage = input.trim();
    setMessages(prev => [...prev, { role: 'user', content: userMessage }]);
    setInput('');
    setIsLoading(true);

    try {
      const response = await axios.post('http://localhost:8000/api/chat/send', {
        message: userMessage,
        session_id: sessionId,
        model: selectedModel,
        provider: selectedProvider
      });

      setSessionId(response.data.session_id);
      setMessages(prev => [...prev, { role: 'assistant', content: response.data.response }]);
    } catch (error) {
      console.error('Failed to send message:', error);
      setMessages(prev => [...prev, { role: 'system', content: 'Error: Failed to send message' }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleSessionSelect = async (session: Session) => {
    setSessionId(session.session_id);
    setShowSessionList(false);
    
    try {
      const response = await axios.get(`http://localhost:8000/api/chat/session/${session.session_id}`);
      setMessages(response.data.history);
    } catch (error) {
      console.error('Failed to load session:', error);
    }
  };

  const handleModelSelect = (model: { name: string; provider: string }) => {
    setSelectedModel(model.name);
    setSelectedProvider(model.provider);
  };

  useInput((input, key) => {
    if (key.return) {
      handleSendMessage();
    } else if (key.escape) {
      exit();
    } else if (key.tab) {
      setShowSessionList(true);
    }
  });

  if (showSessionList) {
    const items = sessions.map(session => ({
      label: `${session.session_id.substring(0, 8)} - ${session.last_message.substring(0, 30)}...`,
      value: session
    }));

    return (
      <SelectInput
        items={items}
        onSelect={handleSessionSelect}
        onCancel={() => setShowSessionList(false)}
      />
    );
  }

  return (
    <Box flexDirection="column" height="100%">
      {/* Header */}
      <Box borderBottom>
        <Text bold>
          Unified Agent v0.1.0
        </Text>
        <Text marginLeft={2} color="blue">
          Model: {selectedModel} ({selectedProvider})
        </Text>
        <Text marginLeft={2} color="green">
          Session: {sessionId?.substring(0, 8) || 'New'}
        </Text>
      </Box>

      {/* Messages */}
      <Box flex={1} overflow="scroll">
        {messages.map((message, index) => (
          <Box key={index} marginBottom={1}>
            <Text bold color={message.role === 'user' ? 'green' : message.role === 'assistant' ? 'blue' : 'gray'}>
              {message.role === 'user' ? 'You' : message.role === 'assistant' ? 'Agent' : 'System'}:
            </Text>
            <Newline />
            <Text>{message.content}</Text>
          </Box>
        ))}

        {isLoading && (
          <Box marginY={1}>
            <Spinner type="dots" />
            <Text marginLeft={2}>Thinking...</Text>
          </Box>
        )}
      </Box>

      {/* Input */}
      <Box borderTop>
        <Text bold color="green">You: </Text>
        <TextInput
          value={input}
          onChange={setInput}
          placeholder="Type your message..."
          focus
        />
      </Box>

      {/* Footer */}
      <Box borderTop>
        <Text color="gray">
          Press Enter to send, Escape to exit, Tab to select session
        </Text>
      </Box>
    </Box>
  );
};

export default App;