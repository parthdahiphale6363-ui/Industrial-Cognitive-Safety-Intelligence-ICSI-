import os
from typing import List, Dict, Any
try:
    from langchain_community.vectorstores import FAISS
except Exception as e:
    print(f"Warning: FAISS import failed: {e}")
    FAISS = None
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

class MultimodalRAGCompliance:
    """
    RAG module querying OSHA/ISO regulatory frameworks using local sentence embeddings
    and FAISS to generate compliance checks and remediation steps.
    """
    def __init__(self):
        # Using a small, fast local embedding model running on CPU
        print("Initializing local HuggingFace embeddings (all-MiniLM-L6-v2)...")
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
        except Exception as e:
            print(f"Warning: Failed to initialize HuggingFaceEmbeddings: {e}")
            self.embeddings = None
        self.vector_store = None
        # Only attempt to build the vector DB if embeddings were created successfully
        if self.embeddings is not None:
            self._initialize_vector_db()
        else:
            print("Skipping FAISS vector store initialization due to missing embeddings.")

    def _initialize_vector_db(self):
        """
        Initializes the Vector Database with safety regulations.
        """
        compliance_rules = [
            Document(
                page_content="OSHA Standard 1910.132: Protective equipment, including personal protective equipment for eyes, face, head, and extremities, protective clothing, respiratory devices, and protective shields and barriers, shall be provided, used, and maintained in a sanitary and reliable condition.",
                metadata={"source": "OSHA 1910.132", "scope": "General PPE"}
            ),
            Document(
                page_content="OSHA Standard 1910.135: The employer shall ensure that each affected employee wears a protective helmet when working in areas where there is a potential for injury to the head from falling objects.",
                metadata={"source": "OSHA 1910.135", "scope": "Head Protection / Hard Hats"}
            ),
            Document(
                page_content="OSHA Standard 1910.133: The employer shall ensure that each affected employee uses appropriate eye or face protection when exposed to eye or face hazards from flying particles, molten metal, liquid chemicals, acids or caustic liquids.",
                metadata={"source": "OSHA 1910.133", "scope": "Eye Protection / Safety Glasses"}
            ),
            Document(
                page_content="ISO 13857: Safety of machinery - Safety distances to prevent hazard zones being reached by upper and lower limbs. Defines critical clearances and minimum safety distances required around moving machinery.",
                metadata={"source": "ISO 13857", "scope": "Machine Safety Distances"}
            ),
            Document(
                page_content="OSHA Standard 1910.212: General requirements for all machines. One or more methods of machine guarding shall be provided to protect the operator and other employees in the machine area from hazards such as those created by point of operation, ingoing nip points, rotating parts, flying chips and sparks.",
                metadata={"source": "OSHA 1910.212", "scope": "Machine Guarding"}
            )
        ]
        
        self.vector_store = FAISS.from_documents(compliance_rules, self.embeddings)
        print("FAISS Vector Database successfully initialized.")

    def query_compliance(self, query: str, k: int = 2) -> List[Dict[str, Any]]:
        """
        Queries the regulatory Vector Database for relevant standards.
        """
        if not self.vector_store:
            return []
        
        docs = self.vector_store.similarity_search(query, k=k)
        results = []
        for doc in docs:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata
            })
        return results

    def generate_mitigation_plan(self, worker_id: str, risk_profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        Synthesizes a compliance mitigation plan by retrieving safety regulations
        matching the specific warning flags or hazards of the worker's risk profile.
        """
        missing_ppe = risk_profile.get("missing_ppe", [])
        primary_hazard = risk_profile.get("primary_hazard_source", "None")
        status = risk_profile.get("status", "SAFE")
        
        remediation_steps = []
        referenced_standards = []
        
        # 1. Handle missing PPE compliance
        for ppe in missing_ppe:
            query = f"Requirement for {ppe.replace('_', ' ')} safety equipment"
            matches = self.query_compliance(query, k=1)
            if matches:
                ref = matches[0]
                remediation_steps.append(
                    f"Action Required: Issue and verify wear of {ppe.replace('_', ' ')} immediately."
                )
                referenced_standards.append(ref["metadata"]["source"])

        # 2. Handle machinery proximity compliance
        if primary_hazard != "None" and status in ["WARNING", "DANGER"]:
            query = "safety distances for machinery and zones"
            matches = self.query_compliance(query, k=1)
            if matches:
                ref = matches[0]
                remediation_steps.append(
                    f"Action Required: Enforce exclusion boundary for Worker {worker_id} around Machine {primary_hazard}."
                )
                referenced_standards.append(ref["metadata"]["source"])
                
        # Fallback general safety context
        if not remediation_steps:
            remediation_steps.append("Action Required: Maintain general spatial safety awareness and PPE checks.")
            referenced_standards.append("OSHA 1910.132")

        return {
            "worker_id": worker_id,
            "overall_status": status,
            "remediation_actions": list(set(remediation_steps)),
            "applicable_regulations": list(set(referenced_standards))
        }
