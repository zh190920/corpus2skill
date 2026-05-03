# Site Performance and Velo by Wix

Optimize your Wix site performance and leverage Velo for custom functionality.

## Site Performance Optimization

### Page Load Speed
Wix automatically optimizes your site for speed:
- Image compression (WebP conversion)
- Lazy loading for below-fold content
- CDN delivery for global performance
- Minified CSS and JavaScript

### Manual Optimization Tips
1. **Images**: Use appropriate sizes before uploading
2. **Videos**: Host on Wix Video or YouTube instead of direct upload
3. **Animations**: Limit the number of animations per page
4. **Fonts**: Use 2-3 fonts maximum per site
5. **Apps**: Remove unused apps that add page weight

### Performance Monitoring
1. Go to "Site Performance" in your dashboard
2. View Core Web Vitals scores:
   - **LCP** (Largest Contentful Paint): < 2.5s
   - **FID** (First Input Delay): < 100ms
   - **CLS** (Cumulative Layout Shift): < 0.1
3. Get recommendations for improvement

## Velo by Wix (Formerly Corvid)

Velo is Wix's full-stack development platform for adding custom functionality.

### Getting Started with Velo
1. Enable Velo: "Dev Mode" > "Turn on Dev Mode" in the editor
2. Access the Velo sidebar for code management
3. Write JavaScript code for frontend and backend

### Frontend Code (Page Code)
- Runs in the browser
- Access page elements using `$w()`
- Handle user interactions and events
- Connect to databases and APIs

### Backend Code (Web Modules)
- Runs on Wix's server infrastructure
- Secure API key storage
- Database operations
- Scheduled jobs (cron)
- HTTP functions for external APIs

### Database Collections
1. Go to "Content Manager" > "Collections"
2. Create a new collection
3. Define fields and data types
4. Set permissions (who can read/write)
5. Connect to page elements using datasets

### Common Velo Use Cases
- Custom forms with validation
- Dynamic pages from database content
- External API integrations
- Email notifications on events
- Custom calculators and tools
- User-specific content and dashboards
