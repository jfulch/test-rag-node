import { OpenRouterClient } from '../src/openrouter-client';
import { loadConfig } from '../src/config';

async function testEmbeddings() {
  try {
    const config = loadConfig();
    const client = new OpenRouterClient(config.openRouterApiKey);

    console.log('Testing embeddings API...');
    
    // Test with a simple string
    const testText = "Hello world";
    
    try {
      const embedding = await client.generateEmbedding(testText, 'openai/text-embedding-ada-002');
      console.log('✅ Embedding generated successfully!');
      console.log(`Embedding dimensions: ${embedding.length}`);
    } catch (error) {
      console.log('❌ Embedding failed:', error instanceof Error ? error.message : error);
    }

  } catch (error) {
    console.error('Test failed:', error);
  }
}

testEmbeddings();