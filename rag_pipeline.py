import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_aws import BedrockEmbeddings, ChatBedrock
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
import boto3

# Load environment variables
load_dotenv()
os.environ["AWS_PROFILE"] = os.getenv("AWS_PROFILE")

# Create Bedrock client
bedrock_client = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"
)

# Initialize embeddings model
embeddings = BedrockEmbeddings(
    client=bedrock_client,
    model_id="amazon.titan-embed-text-v2:0"
)

# Initialize LLM for answer generation
llm = ChatBedrock(
    model_id="us.amazon.nova-lite-v1:0",
    client=bedrock_client,
    model_kwargs={
        "max_tokens_to_sample": 1500,
        "temperature": 0.7
    }
)

# Initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

# ===========================================
# PART 1: DOCUMENT CREATION
# ===========================================

def create_sample_documents():
    """Create sample documents for the knowledge base"""
    
    sample_docs = {
        "renewable_energy.txt": """
Renewable Energy Sources

Renewable energy comes from natural sources that replenish themselves. The main types include solar, wind, hydroelectric, and geothermal power.

Solar Energy:
Solar panels convert sunlight directly into electricity using photovoltaic cells. Solar power is clean, sustainable, and costs have decreased significantly.

Wind Energy:
Wind turbines capture kinetic energy from moving air and convert it to electricity. Wind farms can be built on land or offshore.

Benefits:
- Reduces greenhouse gas emissions
- Decreases dependence on fossil fuels
- Creates jobs in clean energy sector
- Provides long-term energy security
        """,
        
        "climate_change.txt": """
Climate Change and Global Warming

Climate change refers to long-term changes in global temperatures and weather patterns. Human activities have significantly accelerated the process since the 1800s.

Main Causes:
- Burning fossil fuels releases carbon dioxide
- Deforestation reduces CO2 absorption
- Industrial processes emit greenhouse gases

Effects:
- Rising global temperatures
- Melting ice caps and glaciers
- Sea level rise
- Extreme weather events

Solutions include transitioning to renewable energy, improving energy efficiency, and protecting forests.
        """,
        
        "electric_vehicles.txt": """
Electric Vehicles and Transportation

Electric vehicles (EVs) use electric motors powered by rechargeable batteries instead of internal combustion engines.

Types of EVs:
- Battery Electric Vehicles (BEVs): Fully electric
- Plug-in Hybrid Electric Vehicles (PHEVs): Electric + gasoline backup
- Hybrid Electric Vehicles (HEVs): Small electric motor assists gasoline engine

Advantages:
- Zero tailpipe emissions
- Lower operating costs
- Quiet operation
- Instant torque and acceleration

Challenges:
- Limited driving range (improving)
- Charging infrastructure development
- Higher upfront costs (decreasing)
        """
    }
    
    # Create documents directory
    os.makedirs("rag_docs", exist_ok=True)
    
    # Write sample documents
    for filename, content in sample_docs.items():
        with open(f"rag_docs/{filename}", "w") as f:
            f.write(content.strip())
    
    print(f"✅ Created {len(sample_docs)} sample documents in rag_docs/")
    return len(sample_docs)

def test_document_creation():
    """Test document creation"""
    print("\n" + "=" * 50)
    print("📁 TESTING DOCUMENT CREATION")
    print("=" * 50)
    
    num_docs = create_sample_documents()
    
    # Verify files exist
    doc_path = Path("rag_docs")
    files = list(doc_path.glob("*.txt"))
    print(f"📄 Found {len(files)} files: {[f.name for f in files]}")

# test_document_creation()

# ===========================================
# PART 2: DOCUMENT LOADING
# ===========================================

def load_documents(directory_path):
    """Load all text documents from a directory"""
    documents = []
    
    # Get all .txt files
    doc_path = Path(directory_path)
    files = list(doc_path.glob("*.txt"))
    
    print(f"📂 Found {len(files)} files in {directory_path}")
    
    for file in files:
        loader = TextLoader(str(file))
        docs = loader.load()
        documents.extend(docs)
        print(f"  📄 Loaded: {file.name}")
    
    print(f"✅ Loaded {len(documents)} documents total")
    return documents

def process_documents(documents):
    """Split documents into chunks for embedding"""
    chunks = text_splitter.split_documents(documents)
    
    print(f"✅ Split into {len(chunks)} chunks")
    
    # Show sample chunk info
    if chunks:
        avg_size = sum(len(c.page_content) for c in chunks) // len(chunks)
        print(f"  📏 Average chunk size: {avg_size} chars")
    
    return chunks

def test_document_loading():
    """Test document loading and processing"""
    print("\n" + "=" * 50)
    print("📚 TESTING DOCUMENT LOADING")
    print("=" * 50)
    
    documents = load_documents("rag_docs")
    chunks = process_documents(documents)
    
    # Show sample chunk
    if chunks:
        print(f"\n📝 Sample chunk:")
        print(f"  Source: {chunks[0].metadata.get('source', 'Unknown')}")
        print(f"  Content: {chunks[0].page_content[:100]}...")
    
    return chunks

# test_document_loading()

# ===========================================
# PART 3: VECTOR STORE
# ===========================================

def create_vector_store(chunks):
    """Create FAISS vector store from document chunks"""
    print("🔄 Creating embeddings and vector store...")
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    print(f"✅ Vector store created with {vectorstore.index.ntotal} vectors")
    return vectorstore

def save_vector_store(vectorstore, path="knowledge_base"):
    """Save vector store to disk"""
    vectorstore.save_local(path)
    print(f"💾 Vector store saved to '{path}'")

def load_vector_store(path="knowledge_base"):
    """Load vector store from disk"""
    vectorstore = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    print(f"📂 Vector store loaded from '{path}'")
    return vectorstore

def test_vector_store(chunks):
    """Test vector store creation"""
    print("\n" + "=" * 50)
    print("🗄️ TESTING VECTOR STORE")
    print("=" * 50)
    
    vectorstore = create_vector_store(chunks)
    
    # Test save and load
    save_vector_store(vectorstore, "test_knowledge_base")
    loaded_store = load_vector_store("test_knowledge_base")
    print(f"✅ Save/load verified: {loaded_store.index.ntotal} vectors")
    
    return vectorstore

# test_vector_store(test_document_loading())

# ===========================================
# PART 4: SEMANTIC SEARCH
# ===========================================

def search_documents(vectorstore, query, k=3):
    """Search for relevant documents using semantic similarity"""
    print(f"🔍 Searching for: '{query}'")
    
    results = vectorstore.similarity_search(query, k=k)
    
    print(f"✅ Found {len(results)} relevant chunks")
    return results

def search_with_scores(vectorstore, query, k=3):
    """Search with similarity scores"""
    results = vectorstore.similarity_search_with_score(query, k=k)
    
    print(f"🔍 Search results for: '{query}'")
    for doc, score in results:
        source = os.path.basename(doc.metadata.get('source', 'Unknown'))
        print(f"  📄 {source} (score: {score:.4f})")
    
    return results

def test_search(vectorstore):
    """Test semantic search"""
    print("\n" + "=" * 50)
    print("🔍 TESTING SEMANTIC SEARCH")
    print("=" * 50)
    
    test_queries = [
        "What is renewable energy?",
        "How do electric cars work?",
        "What causes climate change?"
    ]
    
    for query in test_queries:
        print(f"\n❓ Query: {query}")
        results = search_with_scores(vectorstore, query, k=2)

# ===========================================
# PART 5: ANSWER GENERATION
# ===========================================

def generate_answer(query, context_docs):
    """Generate an answer using retrieved context"""
    if not context_docs:
        return "No relevant information found in the knowledge base."
    
    # Combine context from retrieved documents
    context = "\n\n".join([doc.page_content for doc in context_docs])
    
    # Create prompt template
    prompt_template = ChatPromptTemplate.from_template(
    """Based on the following context, please answer the question.

    Context:
    {context}

    Question: {question}

    Answer: Provide a clear, concise answer based on the context. If the context doesn't contain enough information to fully answer the question, say so."""
    )
    
    # Format the prompt
    prompt = prompt_template.format(context=context, question=query)
    
    # Generate answer
    response = llm.invoke(prompt)
    return response.content

def test_answer_generation(vectorstore):
    """Test answer generation"""
    print("\n" + "=" * 50)
    print("💬 TESTING ANSWER GENERATION")
    print("=" * 50)
    
    query = "What are the benefits of renewable energy?"
    
    # Retrieve context
    context_docs = search_documents(vectorstore, query, k=3)
    
    # Generate answer
    print(f"\n❓ Question: {query}")
    answer = generate_answer(query, context_docs)
    print(f"🤖 Answer: {answer}")

# ===========================================
# PART 6: COMPLETE RAG PIPELINE
# ===========================================

def ask_rag(vectorstore, question):
    """Complete RAG pipeline: retrieve + generate"""
    print(f"\n{'='*50}")
    print(f"❓ Question: {question}")
    print("-" * 50)
    
    # Step 1: Retrieve relevant documents
    relevant_docs = search_documents(vectorstore, question, k=3)
    
    # Step 2: Generate answer
    answer = generate_answer(question, relevant_docs)
    
    # Step 3: Get sources
    sources = set()
    for doc in relevant_docs:
        source = doc.metadata.get('source', 'Unknown')
        sources.add(os.path.basename(source))
    
    print(f"🤖 Answer: {answer}")
    print(f"📚 Sources: {', '.join(sources)}")
    
    return {
        "question": question,
        "answer": answer,
        "sources": list(sources),
        "num_chunks_used": len(relevant_docs)
    }

def interactive_rag(vectorstore):
    """Interactive RAG session"""
    print("\n🎯 Interactive RAG Mode")
    print("Type 'quit' to exit")
    print("=" * 40)
    
    while True:
        question = input("\n❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not question:
            continue
        
        result = ask_rag(vectorstore, question)

def test_complete_pipeline(vectorstore):
    """Test the complete RAG pipeline"""
    print("\n" + "=" * 50)
    print("🚀 TESTING COMPLETE RAG PIPELINE")
    print("=" * 50)
    
    test_questions = [
        "What is renewable energy?",
        "What are the advantages of electric vehicles?",
        "What causes climate change?",
        "How do solar panels work?"
    ]
    
    for question in test_questions:
        result = ask_rag(vectorstore, question)

# ===========================================
# PART 7: RAG SYSTEM CLASS
# ===========================================

class SimpleRAGPipeline:
    """Complete RAG system in one class"""
    
    def __init__(self):
        self.vectorstore = None
        self.documents = []
        self.chunks = []
        print("✅ RAG Pipeline initialized")
    
    def load_documents(self, directory_path):
        """Load documents from a directory"""
        self.documents = load_documents(directory_path)
        return len(self.documents) > 0
    
    def process_documents(self):
        """Process loaded documents"""
        if not self.documents:
            print("❌ No documents to process. Load documents first.")
            return False
        
        self.chunks = process_documents(self.documents)
        return len(self.chunks) > 0
    
    def create_index(self):
        """Create the vector store"""
        if not self.chunks:
            print("❌ No chunks to index. Process documents first.")
            return False
        
        self.vectorstore = create_vector_store(self.chunks)
        return True
    
    def ask(self, question):
        """Ask a question and get an answer"""
        if not self.vectorstore:
            return "RAG system not ready. Load and process documents first."
        
        return ask_rag(self.vectorstore, question)
    
    def save(self, path="knowledge_base"):
        """Save the vector store"""
        if self.vectorstore:
            save_vector_store(self.vectorstore, path)
    
    def load(self, path="knowledge_base"):
        """Load a saved vector store"""
        self.vectorstore = load_vector_store(path)

def test_rag_class():
    """Test the RAG system class"""
    print("\n" + "=" * 50)
    print("🤖 TESTING RAG SYSTEM CLASS")
    print("=" * 50)
    
    # Initialize
    rag = SimpleRAGPipeline()
    
    # Setup
    create_sample_documents()
    rag.load_documents("rag_docs")
    rag.process_documents()
    rag.create_index()
    
    # Test questions
    questions = [
        "What are the benefits of solar energy?",
        "What types of electric vehicles exist?"
    ]
    
    for q in questions:
        rag.ask(q)
    
    print("\n✅ RAG class test complete!")

if __name__ == "__main__":
    print("🚀 LangChain Day 3 Lab: RAG Pipeline")
    print("=" * 60)
    
    # Run all tests in sequence
    test_document_creation()
    chunks = test_document_loading()
    vectorstore = test_vector_store(chunks)
    test_search(vectorstore)
    test_answer_generation(vectorstore)
    test_complete_pipeline(vectorstore)
    test_rag_class()
    
    print("\n" + "=" * 60)
    print("✅ All tests completed!")
    
    # Uncomment for interactive mode:
    # interactive_rag(vectorstore)