import { RAGSystem } from '../src/rag-system';
import { loadConfig } from '../src/config';

async function main() {
  try {
    // Load configuration from environment variables
    const config = loadConfig();
    
    // Create RAG system instance
    const rag = new RAGSystem({
      openRouterApiKey: config.openRouterApiKey,
      embeddingModel: config.defaultEmbeddingModel,
      chatModel: config.defaultChatModel,
      similarityThreshold: config.similarityThreshold,
      maxResults: config.maxResults
    });

    console.log('🤖 RAG System Example');
    console.log('====================\n');

    // Test connection
    console.log('1. Testing connection to OpenRouter...');
    const isConnected = await rag.testConnection();
    
    if (!isConnected) {
      console.log('❌ Connection failed. Please check your API key.');
      return;
    }
    console.log('✅ Connected successfully!\n');

    // Add some sample documents
    console.log('2. Adding sample documents...');
    
    const documents = [
      {
        content: `
          Node.js is a JavaScript runtime built on Chrome's V8 JavaScript engine. 
          It allows developers to run JavaScript on the server side, enabling the creation 
          of scalable network applications. Node.js uses an event-driven, non-blocking I/O model 
          that makes it lightweight and efficient, perfect for data-intensive real-time applications 
          that run across distributed devices.
        `,
        metadata: { title: 'Node.js Introduction', category: 'technology' }
      },
      {
        content: `
          TypeScript is a programming language developed and maintained by Microsoft. 
          It is a strict syntactical superset of JavaScript and adds optional static type checking 
          to the language. TypeScript is designed for the development of large applications and 
          transcompiles to JavaScript. As TypeScript is a superset of JavaScript, existing 
          JavaScript programs are also valid TypeScript programs.
        `,
        metadata: { title: 'TypeScript Overview', category: 'technology' }
      },
      {
        content: `
          Retrieval-Augmented Generation (RAG) is an AI framework that combines the power of 
          large language models with external knowledge sources. RAG works by first retrieving 
          relevant information from a knowledge base, then using that information to generate 
          more accurate and contextually relevant responses. This approach helps overcome the 
          limitations of language models that rely solely on their training data.
        `,
        metadata: { title: 'RAG Explanation', category: 'ai' }
      }
    ];

    const documentIds = await rag.addDocuments(documents);
    console.log(`✅ Added ${documentIds.length} documents to the knowledge base\n`);

    // Example queries
    const queries = [
      'What is Node.js and what makes it efficient?',
      'How does TypeScript relate to JavaScript?',
      'Explain what RAG is and how it works',
      'What are the benefits of using TypeScript for large applications?'
    ];

    console.log('3. Running example queries...\n');

    for (let i = 0; i < queries.length; i++) {
      const query = queries[i];
      console.log(`Query ${i + 1}: "${query}"`);
      console.log('---');

      const response = await rag.query(query);

      console.log('Answer:', response.answer);
      console.log(`\nSources found: ${response.sources.length}`);
      response.sources.forEach((source, idx) => {
        console.log(`  [${idx + 1}] Similarity: ${source.similarity.toFixed(3)} - ${source.chunk.metadata?.title || 'Unknown'}`);
      });
      console.log(`Tokens used: ${response.metadata.tokensUsed}\n`);
    }

    // Show system statistics
    console.log('4. System Statistics');
    console.log('---');
    console.log(`Total chunks in knowledge base: ${rag.getDocumentCount()}`);
    console.log(`Configuration: ${JSON.stringify(rag.getConfig(), null, 2)}`);

  } catch (error) {
    console.error('❌ Error:', error instanceof Error ? error.message : error);
  }
}

// Run the example
if (require.main === module) {
  main().catch(console.error);
}