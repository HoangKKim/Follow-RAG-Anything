import asyncio
import os
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc
from dotenv import load_dotenv

load_dotenv()

class RAG_Anything:
    def __init__(self):
        self.API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
        self.BASE_URL = os.getenv("AZURE_OPENAI_BASE_URL")
        self.API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
        self.EMBED_MODEL = os.getenv("AZURE_OPENAI_API_EMBEDDING_MODEL")
        self.LLM_MODEL = os.getenv("AZURE_OPENAI_API_LLM_MODEL")

        self.config = RAGAnythingConfig(
            working_dir="./FDF_storage",
            parser="docling",
            parse_method="auto",
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
            content_format = 'docling',
            context_mode='chunk',
            include_headers = False
        )
        self.light_rag = None
        self.rag = None
        

    # ========== LLM ==========
    def llm_model_func(self, prompt, system_prompt=None, history_messages=[], **kwargs):
        return openai_complete_if_cache(
            model=self.LLM_MODEL,
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            use_azure=True,
            api_key=self.API_KEY,
            base_url=self.BASE_URL,
            api_version=self.API_VERSION,
            **kwargs,
        )

    # ========== VISION / MULTIMODAL ==========
    def vision_model_func(
        self,
        prompt,
        system_prompt=None,
        history_messages=[],
        image_data=None,
        messages=None,
        **kwargs,
    ):
        if messages:
            return openai_complete_if_cache(
                model=self.LLM_MODEL,
                prompt="",
                messages=messages,
                use_azure=True,
                api_key=self.API_KEY,
                base_url=self.BASE_URL,
                api_version=self.API_VERSION,
                **kwargs,
            )

        if image_data:
            return openai_complete_if_cache(
                model=self.LLM_MODEL,
                prompt="",
                messages=[
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_data}"
                            },
                        },
                    ]}
                ],
                use_azure=True,
                api_key=self.API_KEY,
                base_url=self.BASE_URL,
                api_version=self.API_VERSION,
                **kwargs,
            )

        return self.llm_model_func(prompt, system_prompt, history_messages, **kwargs)

    # ========== EMBEDDING (DIRECT AZURE OPENAI CALL) ==========
    def _build_embedding_func(self):
        async def embed_wrapper(texts):
            import numpy as np
            
            # Ensure texts is a list
            if isinstance(texts, str):
                texts = [texts]
            
            # Import OpenAI client
            from openai import AsyncAzureOpenAI
            
            # Create Azure OpenAI client
            client = AsyncAzureOpenAI(
                api_key=self.API_KEY,
                api_version=self.API_VERSION,
                azure_endpoint=self.BASE_URL,
            )
            
            # Get embeddings directly from Azure OpenAI
            response = await client.embeddings.create(
                input=texts,
                model=self.EMBED_MODEL,
            )
            
            # Extract embeddings from response and convert to numpy array
            embeddings = [item.embedding for item in response.data]
            
            # Convert to numpy array (required by LightRAG)
            return np.array(embeddings)
        
        return EmbeddingFunc(
            embedding_dim=3072,
            max_token_size=8192,
            func=embed_wrapper,
        )
    
    async def ingest(self, file_path, output_dir="./output"):
        await self.rag.process_document_complete(
            file_path=file_path,
            output_dir=output_dir,
            parse_method="auto",
        )

    async def query(self, question, mode="hybrid"):
        response =  await self.rag.aquery(question, mode=mode)
        return response

    async def initialize(self):
        from lightrag import LightRAG 
        """Call this after creating the instance"""
        self.light_rag = LightRAG(
            working_dir="./FDF_storage",
            llm_model_func=self.llm_model_func,
            embedding_func=self._build_embedding_func(),
        )
        self.rag = RAGAnything(
            config=self.config,
            lightrag=self.light_rag,
            vision_model_func=self.vision_model_func

        )

# ================== USAGE ==================
if __name__ == "__main__":
    async def main():
        rag_anything = RAG_Anything()
        await rag_anything.initialize()  # Initialize async components

        # 1. Query with text
        queries = [
            "What does SBF represent for?",
            "What are c-directives at Bosch?",
            "Explain the release processes described in the document.",
        ]

        # Correct way to gather multiple async queries
        response = await asyncio.gather(
            *[rag_anything.query(query) for query in queries]
        )
        
        # Store response in md file
        for query, res in zip(queries, response):
            result = (
                f"==========================================\n"
                f"### Question:\n {query}\n\n"
                f"### Answer:\n {res}\n\n"
                f"=========================================="
            )
            print(result)
            # Save in md file
            with open("response/text_responses.md", "a", encoding="utf-8") as f:
                f.write(result + "\n\n")
        
        # 2. Query with multimodal item (table)
        table_result = await rag_anything.rag.aquery_with_multimodal(
            query = "Explain the table content",
            multimodal_content=[{
                "type": "table",
                "table_data": """
                    Regulation,Entire regulation or individual document,SOCOS file name,Creating central department
                    RBGF 100,Complete regulation,RBGF-00100-000_VAW,C/LS
                    RBGF 101,Complete regulation,,C/SBO
                    RBGF 104,Complete regulation,RBGF-00104-000_VAW,C/RMS
                    RBGF 109,Complete control,RBGF-00109-000_VAW,C/ICS
                    RBGF 120,Complete regulation,RBGF-00120-000_VAW,C/CM
                    RBGF 185,Complete regulation,RBGF-00185-000_VAW,G5/PJ-BPE
                    """,
            }],
            mode="hybrid"
        )
        # Save in md file
        with open("response/table_responses.md", "w", encoding="utf-8") as f:
            f.write(table_result + "\n\n")
        print(table_result)

        # 3. Query with multimodal item (image)
        image_result = await rag_anything.rag.aquery_with_multimodal(
            query = "Explain the image content",
            multimodal_content=[{
                "type": "image",
                "image_path": "./img_input.png"
            }],
            mode="hybrid"
        )
        # Save in md file
        with open("response/image_responses.md", "w", encoding="utf-8") as f:
            f.write(image_result + "\n\n")
        print(image_result)

    asyncio.run(main())