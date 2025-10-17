# Enhanced RAG System with TypeScript and OpenRouter

A production-ready Retrieval-Augmented Generation (RAG) system built with TypeScript and Node.js, featuring persistent storage, semantic search, and auto-loading capabilities.

## 🚀 Features

- � **Persistent Knowledge Base**: Auto-saves to JSON storage, survives restarts
- 🔄 **Auto-Loading**: Automatically detects and loads new files from data folder
- 🧠 **Semantic Search**: Enhanced TF-IDF embedding with cosine similarity
- 📄 **Smart Chunking**: Paragraph-aware text splitting for better context
- 🤖 **AI Integration**: OpenRouter API integration for chat completions
- 💻 **Multiple Interfaces**: Interactive CLI, one-shot queries, and programmatic API
- 🔧 **TypeScript**: Full type safety and modern JavaScript features
- ⚡ **Fast Startup**: Loads pre-computed embeddings from storage (200ms vs 2s)

## Prerequisites

- Node.js (v16 or higher)
- npm or yarn
- OpenRouter API key

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd test-rag-node
```

2. Install dependencies:
```bash
npm install
```

3. Set up environment variables:
```bash
# Create .env file with your OpenRouter API key
echo "OPENROUTER_API_KEY=your_key_here" > .env
```

4. Add documents to the data folder:
```bash
# The system auto-loads .txt and .md files from data/
echo "Your knowledge content here" > data/my-document.txt
```

5. Start using the system:
```bash
npm run cli interactive
```

## 📚 Data Management

### **Auto-Loading System**
- Drop `.txt` or `.md` files in the `data/` folder
- System automatically detects and loads new files on startup
- Files are processed once and stored in `storage/knowledge-base.json`
- Subsequent startups load from fast JSON storage (~200ms)

### **Interactive Commands**
```bash
help        # Show all commands
status      # Knowledge base statistics  
add <file>  # Add individual document
refresh     # Re-scan data folder for new files
clear       # Clear all data
exit        # Quit
```

### **Sample Data Included**
- `nodejs-info.txt` - Node.js overview
- `typescript-info.txt` - TypeScript information  
- `rag-explanation.txt` - RAG concepts
- `python-info.txt` - Python programming guide

## 🏗️ System Architecture

The system features three RAG implementations:

### **Enhanced RAG System** (Recommended)
- ✅ **Semantic similarity** using TF-IDF vectors
- ✅ **Persistent storage** with auto-save/load
- ✅ **Smart chunking** preserves context
- ✅ **Auto-detection** of new files
- ✅ **Production-ready** performance

### **Simple RAG System** (Basic)
- ⚠️ **Keyword matching** only
- ⚠️ **No persistence** (loads fresh each time)
- ⚠️ **Basic chunking** may fragment content

### **LlamaIndex Integration** (Experimental)
- 🔧 **Professional framework** integration
- ⚠️ **Configuration challenges** with embedding models

## 🎮 Usage Modes

### **1. Interactive Mode** (Most Popular)
```bash
npm run cli interactive
# Features auto-loaded documents, conversational interface
```

### **2. One-Shot Queries**
```bash
npx ts-node src/cli.ts query -q "What is Node.js?"
npx ts-node src/cli.ts query -q "How do I start?" -c "I'm a beginner"
```

### **3. Document Management**
```bash
npx ts-node src/cli.ts add-document -f ./my-doc.txt
npx ts-node src/cli.ts test-connection
```

### **4. Programmatic Usage**
```typescript
import { EnhancedRAGSystem } from './src/enhanced-rag-system';

const rag = new EnhancedRAGSystem({
  openRouterApiKey: process.env.OPENROUTER_API_KEY!
});

// Auto-loads from data/ folder and storage/
const response = await rag.query("What is TypeScript?");
console.log(response.answer);
```

## 🔧 API Reference

### EnhancedRAGSystem

The main production-ready RAG implementation.

#### Constructor
```typescript
new EnhancedRAGSystem(config: EnhancedRAGConfig)

interface EnhancedRAGConfig {
  openRouterApiKey: string;
  chatModel?: string;           // default: 'anthropic/claude-3-haiku'
  maxResults?: number;          // default: 5
  chunkSize?: number;           // default: 1000
  chunkOverlap?: number;        // default: 200
  storagePath?: string;         // default: './storage/knowledge-base.json'
  dataPath?: string;            // default: './data'
}
```

#### Key Methods

- `query(question: string, context?: string): Promise<EnhancedRAGResponse>`
  - Main query method with semantic search
  - Returns answer with sources and similarity scores

- `addDocument(content: string, metadata?: object): Promise<string>`
  - Adds document with auto-save to storage
  - Returns document ID

- `getStats(): {totalDocuments: number, totalChunks: number, storageSize: string}`
  - Knowledge base statistics

- `refreshFromDataFolder(): Promise<void>`
  - Re-scan data folder for new/updated files

- `clearKnowledgeBase(): Promise<void>`
  - Clear all data and storage

### Response Format
```typescript
interface EnhancedRAGResponse {
  answer: string;                    // AI-generated response
  sources: Array<{
    content: string;                 // Retrieved chunk content
    metadata: Record<string, any>;   // File info, timestamps, etc.
    similarity: number;              // Relevance score (0-1)
  }>;
  metadata: {
    tokensUsed?: number;            // OpenRouter usage
    model: string;                  // AI model used
    retrievedChunks: number;        // Number of sources found
    searchMethod: string;           // 'enhanced-semantic'
  };
}
```

## 🏃‍♂️ Performance & Storage

### **Startup Performance**
- **First run**: 2-3 seconds (processes documents)
- **Subsequent runs**: ~200ms (loads from JSON)
- **Storage size**: ~20KB for sample documents

### **File Structure**
```
├── data/                    # Drop documents here (.txt, .md)
│   ├── nodejs-info.txt
│   ├── typescript-info.txt
│   └── python-info.txt
├── storage/                 # Auto-generated
│   └── knowledge-base.json  # Persistent vector database
├── src/                     # Source code
│   ├── enhanced-rag-system.ts  # Main implementation
│   ├── cli.ts                  # Command interface
│   └── config.ts               # Environment setup
└── dist/                    # Compiled output (npm run build)
```

## 🏗️ Architecture Deep Dive

### Data Flow
1. **Auto-Detection**: System checks file timestamps vs storage
2. **Smart Chunking**: Paragraph-aware splitting preserves context  
3. **Embedding**: TF-IDF vectors for semantic similarity
4. **Storage**: JSON persistence with pre-computed embeddings
5. **Retrieval**: Cosine similarity search with relevance scoring
6. **Generation**: OpenRouter AI with retrieved context

### Chunking Strategy
```typescript
// Enhanced paragraph-aware chunking
1. Split by double newlines (paragraphs)
2. Combine paragraphs up to chunk size limit
3. Fall back to sentence splitting for oversized content
4. Preserve complete thoughts and context
```

### Embedding Approach
```typescript
// Simple but effective TF-IDF implementation  
1. Word frequency analysis
2. Normalized vectors (100 dimensions)
3. Cosine similarity for retrieval
4. Local processing (no API calls for embeddings)
```

## 🎯 Use Cases

### **Perfect For**
- 📖 **Company documentation** - HR policies, procedures, guides
- 🔬 **Research knowledge base** - Papers, articles, notes
- 📚 **Educational content** - Course materials, textbooks
- 💼 **Product documentation** - APIs, user manuals, FAQs
- 🏠 **Personal knowledge** - Notes, articles, references

### **Example Workflows**
```bash
# Corporate knowledge base
cp company-policies/* data/
npm run cli interactive
# Ask: "What's our vacation policy?"

# Research assistant  
cp research-papers/* data/
npm run cli interactive
# Ask: "What are the latest findings on X?"

# Development docs
cp api-docs/* data/  
npm run cli interactive
# Ask: "How do I authenticate with the API?"
```

## 🤖 Supported Models

The system uses OpenRouter for AI completions:

### **Chat Models** (Recommended)
- `anthropic/claude-3-haiku` ⭐ (Default - fast & cost-effective)
- `anthropic/claude-3-sonnet` (Better quality, slower)
- `openai/gpt-3.5-turbo` (Alternative option)
- `openai/gpt-4` (Highest quality, most expensive)

### **Embedding Strategy**
- 🚀 **Local TF-IDF embeddings** (no API costs!)
- ⚡ **Fast processing** and retrieval
- 🎯 **Effective semantic matching** for most use cases
- 💰 **Zero embedding costs** vs external APIs

## 🛠️ Development

### Available Scripts
```bash
npm run build        # Compile TypeScript → dist/
npm run cli          # Run CLI with ts-node (development)  
npm start           # Run compiled JavaScript (production)
npm run clean       # Remove dist/ folder
npm test            # Run tests (when implemented)
```

### Project Structure
```
src/
├── enhanced-rag-system.ts   # 🌟 Main RAG implementation
├── simple-rag-system.ts     # Basic keyword-based RAG
├── llama-rag-system.ts      # LlamaIndex integration
├── cli.ts                   # Interactive & command interface
├── config.ts                # Environment configuration
├── openrouter-client.ts     # API client
└── vector-store.ts          # Legacy vector storage

test/
├── compare-rag-systems.ts   # Performance comparisons
└── basic-test.ts           # Simple functionality tests

examples/
└── basic-usage.ts          # Usage examples
```

## Troubleshooting

### Common Issues

1. **API Key Issues**
   - Ensure your OpenRouter API key is correctly set in `.env`
   - Check that your account has sufficient credits

2. **Model Availability**
   - Some models may not be available in your region
   - Try different models if you encounter errors

3. **Memory Usage**
   - The in-memory vector store may consume significant RAM with large datasets
   - Consider implementing persistent storage for production use

4. **Rate Limiting**
   - OpenRouter has rate limits; implement retry logic for production

### Error Messages

- `OPENROUTER_API_KEY environment variable is required`: Set your API key in `.env`
- `OpenRouter API error: 401`: Invalid API key
- `OpenRouter API error: 429`: Rate limit exceeded
- `No embedding returned from API`: Model issue or API error

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Next Steps

Potential improvements for production use:

- [ ] Persistent vector storage (Redis, PostgreSQL with pgvector)
- [ ] Streaming responses for better UX
- [ ] Document preprocessing (PDF, Word, etc.)
- [ ] Advanced chunking strategies
- [ ] Caching layer for embeddings
- [ ] Monitoring and analytics
- [ ] Rate limiting and retry logic
- [ ] Web interface
- [ ] Docker containerization