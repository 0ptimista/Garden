```{=html}
<%
  const tagsOf = (item) => {
    if (Array.isArray(item.categories)) return item.categories;
    if (!item.categories) return [];
    return String(item.categories).split(",").map((s) => s.trim()).filter(Boolean);
  };
%>
<ul class="archive-list">
  <% for (const item of items) { %>
    <li class="archive-row">
      <time class="archive-date"><%- item.date %></time>
      <a class="archive-title no-external" href="<%- item.path %>"><%= item.title %></a>
      <span class="archive-tags">
        <% for (const tag of tagsOf(item)) { %>
          <a class="archive-tag no-external" href="/categories/<%- tag %>.html">#<%- tag %></a>
        <% } %>
      </span>
    </li>
  <% } %>
</ul>
```
