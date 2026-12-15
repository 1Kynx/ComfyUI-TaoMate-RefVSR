import { app } from "../../scripts/app.js";

// Keep the flat input names and link indices used by existing four-image graphs.
// Only trim empty sockets after the last connection. Gaps can be reconnected.
function syncReferences(node, names) {
    const slots = node.inputs.flatMap((input, i) => names.includes(input.name) ? [i] : []);
    const last = slots.findLastIndex(i => node.isInputConnected(i));
    const count = Math.min(names.length, last + 2);
    for (let i = slots.length - 1; i >= count; i--) {
        node.removeInput(slots[i]);
    }
    for (let i = slots.length; i < count; i++) {
        node.addInput(names[i], "IMAGE", { shape: 7 });
    }
}

app.registerExtension({
    name: "TaoMate.RefVSR.ReferenceInputs",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "TaoMateVSRConditioning") return;
        const names = Object.keys(nodeData.input.optional).filter(k => /^reference_\d+$/.test(k));
        const pending = new WeakSet();
        function schedule(node) {
            if (pending.has(node)) return;
            pending.add(node);
            // ComfyUI finishes restoring saved links after configure() returns.
            queueMicrotask(() => {
                pending.delete(node);
                syncReferences(node, names);
            });
        }
        for (const hook of ["onNodeCreated", "onConfigure", "onConnectionsChange"]) {
            const original = nodeType.prototype[hook];
            nodeType.prototype[hook] = function (...args) {
                const result = original?.apply(this, args);
                schedule(this);
                return result;
            };
        }
    },
});
