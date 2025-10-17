import { RAGSystem } from '../src/rag-system';

async function testRAG() {
  console.log('🧪 RAG System Test');
  console.log('==================\n');

  // Note: You'll need to set OPENROUTER_API_KEY in your .env file
  const apiKey = process.env.OPENROUTER_API_KEY;
  
  if (!apiKey) {
    console.log('❌ Please set OPENROUTER_API_KEY in your .env file');
    console.log('Copy .env.example to .env and add your API key');
    return;
  }

  try {
    const rag = new RAGSystem({
      openRouterApiKey: apiKey,
      embeddingModel: 'text-embedding-3-small',
      chatModel: 'anthropic/claude-3-haiku',
      similarityThreshold: 0.7,
      maxResults: 3
    });

    console.log('✅ RAG System initialized');
    
    // Test connection
    console.log('🔌 Testing connection...');
    const connected = await rag.testConnection();
    
    if (!connected) {
      console.log('❌ Connection failed. Check your API key.');
      return;
    }
    
    console.log('✅ Connection successful!\n');

    // Add a simple test document
    console.log('📄 Adding test document...');
    await rag.addDocument(
      'TypeScript is a programming language that builds on JavaScript by adding static type definitions. It helps catch errors early and makes code more maintainable.',
      { title: 'TypeScript Basics' }
    );
    console.log('✅ Document added\n');

    // Test query
    console.log('❓ Testing query...');
    const response = await rag.query('What is TypeScript?');
    
    console.log('📝 Answer:', response.answer);
    console.log(`📊 Found ${response.sources.length} relevant sources`);
    console.log('✅ Test completed successfully!');

  } catch (error) {
    console.log('❌ Test failed:', error instanceof Error ? error.message : error);
  }
}

testRAG();