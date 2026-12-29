```{=html}
<div class="home-category-grid">
  <% for (const item of items) { %>
    <% if (!item.show_on_home) continue; %>
    <div class="home-category">
      <div class="home-category-kind"><%- item.label %></div>
      <section class="level3">
        <h3><a class="no-external" href="/categories/<%- item.id %>.html"><%- item.id %></a></h3>
        <p><%- item.summary %></p>
        <div class="home-category-entry" data-category-latest="<%- item.id %>"></div>
      </section>
    </div>
  <% } %>
</div>
```
