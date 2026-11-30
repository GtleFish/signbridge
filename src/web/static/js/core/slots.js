export function fillSlots(signs, vocabulary) {
  const slots = {
    service_type: null, item_type: null, modifiers: {}, utensils: [],
    price_inquiry: false, payment_method: null, social: [],
  };
  for (const { label } of signs) {
    const entry = vocabulary[label];
    if (!entry) continue;
    switch (entry.slot) {
      case "service": slots.service_type = label; break;
      case "item": slots.item_type = label; break;
      case "price": slots.price_inquiry = true; break;
      case "payment": slots.payment_method = label; break;
      case "utensil":
        if (!slots.utensils.includes(label)) slots.utensils.push(label);
        break;
      case "social":
        if (!slots.social.includes(label)) slots.social.push(label);
        break;
      default: slots.modifiers[entry.slot] = label;
    }
  }
  return slots;
}

export function describeSlots(slots, vocabulary) {
  const text = label => vocabulary[label].text;
  const fields = [];
  const add = (label, value) => { if (value) fields.push({ label, value }); };
  add("Hình thức", slots.service_type && text(slots.service_type));
  add("Loại món", slots.item_type && text(slots.item_type));
  add("Tùy chỉnh", Object.values(slots.modifiers).map(text).join(", "));
  add("Xin thêm", slots.utensils.map(text).join(", "));
  add("Giá", slots.price_inquiry && "Khách hỏi giá");
  add("Thanh toán", slots.payment_method && text(slots.payment_method));
  add("Tiện ích và giao tiếp", slots.social.map(text).join(", "));

  const phrases = [];
  if (slots.item_type) phrases.push("Xin " + text(slots.item_type).toLocaleLowerCase("vi"));
  if (slots.service_type) phrases.push(text(slots.service_type).toLocaleLowerCase("vi"));
  for (const label of Object.values(slots.modifiers)) phrases.push(text(label).toLocaleLowerCase("vi"));
  if (slots.utensils.length) {
    phrases.push("xin thêm " + slots.utensils.map(label => text(label).toLocaleLowerCase("vi")).join(", "));
  }
  if (slots.price_inquiry) phrases.push("xin hỏi giá");
  if (slots.payment_method) phrases.push("thanh toán bằng " + text(slots.payment_method).toLocaleLowerCase("vi"));
  for (const label of slots.social) phrases.push(text(label).toLocaleLowerCase("vi"));
  const sentence = phrases.length ? phrases.join("; ") : "";
  const intentText = sentence ? sentence[0].toLocaleUpperCase("vi") + sentence.slice(1) + "." : "";

  const suggestions = [slots.service_type, slots.payment_method, ...slots.social]
    .filter(Boolean).map(label => vocabulary[label].suggestion);
  if (slots.price_inquiry) suggestions.unshift("Dạ, em sẽ kiểm tra giá cho anh/chị ạ.");
  if (slots.item_type || Object.keys(slots.modifiers).length) {
    suggestions.unshift("Dạ, em đã ghi nhận yêu cầu về món ạ.");
  }
  if (slots.utensils.length) {
    suggestions.push("Dạ, em sẽ lấy thêm " + slots.utensils.map(label => text(label).toLocaleLowerCase("vi")).join(", ") + " ạ.");
  }
  return { fields, intentText, suggestion: suggestions.filter(Boolean).join(" ") };
}
