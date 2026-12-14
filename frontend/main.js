import { scrollToBottom, createMessageElement, createLoadingMessage, cleanAnswer } from "./utils.js";

const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");
const tongueImageInput = document.getElementById("tongue-image");
const newConversationBtn = document.getElementById("new-conversation-btn");
const CONVERSATION_STORAGE_KEY = "tcm_conversation_id";

sendBtn.addEventListener("click", sendMessage);
newConversationBtn.addEventListener("click", createConversation);
userInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

async function createConversation() {
    newConversationBtn.disabled = true;
    try {
        const formData = new FormData();
        formData.append("user_id", "1");
        const response = await fetch(CONFIG.CONVERSATIONS_URL, {
            method: "POST",
            body: formData
        });
        if(!response.ok) throw new Error("新建会话失败");
        const conversation = await response.json();
        localStorage.setItem(CONVERSATION_STORAGE_KEY, String(conversation.id));
        chatBox.replaceChildren();
        appendMessage("已创建新会话，请描述您的症状或上传舌象图片。", "bot");
    } catch(err) {
        appendMessage(`[请求失败] ${err.message}`, "bot");
    } finally {
        newConversationBtn.disabled = false;
    }
}

async function sendMessage() {
    const prompt = userInput.value.trim();
    const imageFile = tongueImageInput.files[0];

    if(!prompt && !imageFile) return;

    if(prompt) appendMessage(prompt, "user");
    if(imageFile){
        const imgUrl = URL.createObjectURL(imageFile);
        appendMessage(null, "user", imgUrl);
    }

    userInput.value = "";
    tongueImageInput.value = "";
    userInput.disabled = true;
    sendBtn.disabled = true;

    const loadingMsg = createLoadingMessage();
    chatBox.appendChild(loadingMsg);
    scrollToBottom(chatBox);

    try {
        const formData = new FormData();
        if(prompt) formData.append("user_input", prompt);
        if(imageFile) formData.append("tongue_image", imageFile);
        const conversationId = localStorage.getItem(CONVERSATION_STORAGE_KEY);
        if(conversationId) formData.append("conversation_id", conversationId);

        const response = await fetch(`${CONFIG.API_URL}`, {
            method: "POST",
            body: formData
        });

        if(!response.ok) {
            if(response.status === 404) {
                localStorage.removeItem(CONVERSATION_STORAGE_KEY);
            }
            let detail = "网络请求失败";
            try {
                const errorData = await response.json();
                detail = errorData.detail || detail;
            } catch (_) {
                // Keep the generic message when the response is not JSON.
            }
            throw new Error(detail);
        }

        const data = await response.json();
        if(data.conversation_id) {
            localStorage.setItem(CONVERSATION_STORAGE_KEY, String(data.conversation_id));
        }
        const answer = cleanAnswer(data.answer || "[后端未返回回答]");

        loadingMsg.remove();
        appendMessage(answer, "bot");
        if(Array.isArray(data.references) && data.references.length) {
            const referenceText = data.references
                .map((item, index) => {
                    const chapter = item.chapter ? ` · ${item.chapter}` : "";
                    const citationNumber = item.citation_number || index + 1;
                    return `[资料${citationNumber}] ${item.title || "未命名资料"}${chapter}\n${item.source || "本地知识库"}`;
                })
                .join("\n\n");
            appendMessage(`参考资料\n${referenceText}`, "bot");
        }

    } catch(err) {
        loadingMsg.remove();
        appendMessage(`[请求失败] ${err.message}`, "bot");
        console.error(err);
    } finally {
        userInput.disabled = false;
        sendBtn.disabled = false;
        userInput.focus();
    }
}

function appendMessage(text, sender, imageUrl=null) {
    const msg = createMessageElement(text, sender, imageUrl);
    chatBox.appendChild(msg);
    scrollToBottom(chatBox);
}
